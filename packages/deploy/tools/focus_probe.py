"""Find a fixed focus (lens position) for one OAK and measure how much it changes the focal length.

    cd packages/deploy
    pixi run -e hw python tools/focus_probe.py oak_1        # oak_node and the calibration scripts must NOT be running

The camera runs in the deployment mode (full sensor, resized to 1344x1008). The window shows the lens position, the
ChArUco corners found and a sharpness score of the board (higher = sharper). Keys, in the window or typed in the
terminal followed by Enter (the window doesn't always get key events); in the terminal a number N + Enter also sets
the lens to N:
    a        autofocus (continuous) on what is in view: hold the board where the camera has to work, wait for
             the lens position to settle
    [ ]      lens -1 / +1 (manual)          { }   lens -5 / +5          r   back to the factory position
    m        MEASURE the focal scale of the current lens position: put the board STILL (lean it on something)
             where it is detected sharply enough at both positions (closer than the working distance is fine),
             as large in the image as possible. The probe reads the corners at the factory position and at the
             current one and fits the scale of the second about the principal point.
    s        save the current frame to <repo>/raw_data/focus_probe/
    q        quit and print the station.yaml entry

Why: the lens is held still (autofocus would change K on the fly), and the factory K is calibrated at the factory
position only. Moving the lens shifts the focal length by a fraction of a percent to a few percent ("focus
breathing"); deploy.hw.oak multiplies fx, fy of the factory K by focal_scale. Board: the calib-cams default.
"""
import argparse
import select
import sys
import time

import cv2
import numpy as np

SIZE = (1344, 1008)
BOARD = ((7, 5), 0.030, 0.022, cv2.aruco.DICT_5X5_100)
SETTLE_S = 1.0          # after a lens move
N_AVG = 10              # frames averaged per corner reading


def main():
    import depthai as dai

    from deploy import config as cfg
    from deploy.hw.oak import assign, connected_mxids
    from kinematics import contract

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("camera", choices=contract.CAMERAS)
    args = ap.parse_args()

    conf = cfg.load()["cameras"]
    mxid = assign([args.camera], conf.get("mxid"), connected_mxids())[args.camera]
    info = next(d for d in dai.Device.getAllAvailableDevices() if d.getMxId() == mxid)
    dev = dai.Device(info, maxUsbSpeed=dai.UsbSpeed.SUPER)
    calib = dev.readCalibration()
    a = dai.CameraBoardSocket.CAM_A
    factory = calib.getLensPosition(a)
    K = np.array(calib.getCameraIntrinsics(a, *SIZE), np.float64)
    c0 = K[:2, 2]

    p = dai.Pipeline()
    rgb = p.create(dai.node.ColorCamera)
    rgb.setBoardSocket(a)
    rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1352X1012)
    rgb.setFps(15)
    rgb.initialControl.setManualFocus(factory)
    xo = p.create(dai.node.XLinkOut)
    xo.setStreamName("isp")
    rgb.isp.link(xo.input)
    xi = p.create(dai.node.XLinkIn)
    xi.setStreamName("ctrl")
    xi.out.link(rgb.inputControl)
    dev.startPipeline(p)
    q = dev.getOutputQueue("isp", maxSize=2, blocking=False)
    ctrl = dev.getInputQueue("ctrl")

    def set_lens(v):
        c = dai.CameraControl()
        c.setManualFocus(int(np.clip(v, 0, 255)))
        ctrl.send(c)

    def autofocus():
        c = dai.CameraControl()
        c.setAutoFocusMode(dai.CameraControl.AutoFocusMode.CONTINUOUS_VIDEO)
        ctrl.send(c)

    size_, mm, dict_ = BOARD[0], BOARD[1:3], cv2.aruco.getPredefinedDictionary(BOARD[3])
    det = cv2.aruco.CharucoDetector(cv2.aruco.CharucoBoard(size_, *mm, dict_))

    def grab():
        f = q.get()
        img = cv2.resize(f.getCvFrame(), SIZE, interpolation=cv2.INTER_AREA)
        return img, f.getLensPosition()

    def detect(gray):
        cc, ids, _, _ = det.detectBoard(gray)
        if ids is None or len(ids) < 6:
            return None
        return ids.ravel(), cc.reshape(-1, 2)

    def sharpness(gray, uv):
        x0, y0 = np.maximum(uv.min(0).astype(int) - 10, 0)
        x1, y1 = uv.max(0).astype(int) + 10
        roi = gray[y0:y1, x0:x1].astype(np.float64)
        g = np.hypot(cv2.Sobel(roi, cv2.CV_64F, 1, 0), cv2.Sobel(roi, cv2.CV_64F, 0, 1))
        return float(np.percentile(g, 99) / (np.percentile(roi, 95) - np.percentile(roi, 5) + 1e-6))

    def read_corners(lens):
        """Mean corner pixels over N_AVG frames at `lens` -> {id: uv} (ids seen in every frame) or None."""
        set_lens(lens)
        t = time.time()
        while time.time() - t < SETTLE_S:
            grab()
        seen = []
        for _ in range(N_AVG):
            d = detect(cv2.cvtColor(grab()[0], cv2.COLOR_BGR2GRAY))
            if d is None:
                return None
            seen.append(dict(zip(d[0].tolist(), d[1])))
        common = set.intersection(*(set(s) for s in seen))
        return {i: np.mean([s[i] for s in seen], 0) for i in common} if len(common) >= 6 else None

    def measure(lens):
        ref = read_corners(factory)
        new = read_corners(lens)
        set_lens(lens)
        if ref is None or new is None:
            return None, "board not found at " + ("the factory position" if ref is None else f"lens {lens}")
        ids = sorted(set(ref) & set(new))
        p0 = np.array([ref[i] for i in ids]) - c0
        p1 = np.array([new[i] for i in ids]) - c0
        s = float(np.sum(p0 * p1) / np.sum(p0 * p0))
        resid = float(np.sqrt(np.mean(np.sum((p1 - s * p0) ** 2, 1))))
        radius = float(np.sqrt(np.mean(np.sum(p0 ** 2, 1))))
        return {"scale": s, "resid_px": resid, "n": len(ids), "radius_px": radius}, None

    print(f"{args.camera}: {mxid}, factory lens {factory}, fx {K[0, 0]:.1f} at {SIZE[0]}x{SIZE[1]}")
    print("keys: a autofocus | [ ] lens -/+1 | { } -/+5 | r factory | m measure focal scale | q quit")
    lens, manual, result, last_print = factory, True, None, 0.0
    try:
        while True:
            img, got = grab()
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            d = detect(gray)
            sharp = sharpness(gray, d[1]) if d is not None else None
            if not manual:
                lens = got
            view = cv2.resize(img, (SIZE[0] // 2, SIZE[1] // 2))
            if d is not None:
                for u, v in d[1] / 2:
                    cv2.circle(view, (int(u), int(v)), 3, (0, 255, 0), -1)
            lines = [f"lens {got} ({'manual' if manual else 'AUTOFOCUS'}), factory {factory}",
                     f"board: {len(d[0])} corners, sharpness {sharp:.2f}" if d is not None else "board: not found"]
            if result:
                lines.append(f"lens {result['lens']}: focal_scale {result['scale']:.5f} "
                             f"(fit residual {result['resid_px']:.2f} px over {result['n']} corners)")
            for k, t in enumerate(lines):
                cv2.putText(view, t, (12, 30 + 30 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(f"focus probe {args.camera}", view)
            if time.time() - last_print > 1.0:
                print("  " + " | ".join(lines[:2]), flush=True)
                last_print = time.time()
            key = cv2.waitKey(1)
            key = -1 if key == -1 else key & 0xFF
            if key == -1 and sys.stdin.isatty() and select.select([sys.stdin], [], [], 0)[0]:
                line = sys.stdin.readline().strip()
                if line.isdigit():
                    lens, manual = int(np.clip(int(line), 0, 255)), True
                    set_lens(lens)
                    print(f"  lens -> {lens}", flush=True)
                    continue
                key = ord(line[0]) if len(line) == 1 else -1
                if key == -1 and line:
                    print(f"  unknown command {line!r}: a [ ] {{ }} r m s q, or a lens number", flush=True)
            if key == ord("q"):
                break
            if key == ord("s"):
                out = cfg.DEPLOY_ROOT.parents[1] / "raw_data" / "focus_probe"
                out.mkdir(parents=True, exist_ok=True)
                path = out / f"{args.camera}_{time.strftime('%H%M%S')}_lens{got}.png"
                cv2.imwrite(str(path), img)
                print(f"  saved {path} ({'board: ' + str(len(d[0])) + ' corners' if d is not None else 'no board'})",
                      flush=True)
            if key == ord("a"):
                autofocus()
                manual = False
            elif key in map(ord, "[]{}r"):
                if not manual:
                    lens, manual = got, True
                lens = factory if key == ord("r") else lens + {"[": -1, "]": 1, "{": -5, "}": 5}[chr(key)]
                lens = int(np.clip(lens, 0, 255))
                set_lens(lens)
            elif key == ord("m"):
                if not manual:
                    lens, manual = got, True
                    set_lens(lens)
                print(f"measuring lens {lens} against the factory {factory}: keep the board still...", flush=True)
                r, why = measure(lens)
                if r is None:
                    print(f"  failed: {why}")
                else:
                    result = dict(r, lens=lens)
                    ok = r["resid_px"] < 0.5 and r["radius_px"] > 150
                    print(f"  focal_scale {r['scale']:.5f} ({100 * (r['scale'] - 1):+.2f} %), fit residual "
                          f"{r['resid_px']:.2f} px over {r['n']} corners at {r['radius_px']:.0f} px from the centre"
                          + ("" if ok else "  (UNRELIABLE: the board moved, or is too small/central: retry)"))
    finally:
        cv2.destroyAllWindows()
        dev.close()
    if result:
        print(f"\nstation.yaml cameras.lens entry:\n  lens: {{{args.camera}: {{position: {result['lens']}, "
              f"focal_scale: {result['scale']:.5f}}}}}")
    else:
        print("\nno focal scale measured (press m with the board still): nothing to put in station.yaml")
    return 0


if __name__ == "__main__":
    sys.exit(main())
