"""Live hand-eye calibration (eye-to-hand): an AprilTag rigidly fixed on the Franka flange, seen by the calibrated
OAKs at 10-20 arm poses. Writes world_base_calib.json (T_base_world: table frame -> robot base frame).

    cd packages/deploy
    pixi run -e hw calib-handeye                  # ROS_DOMAIN_ID=7; oak_node must NOT be running
    pixi run -e hw calib-handeye --resolve ../../raw_data/calib/handeye_dec05   # solve a saved run again

Needs the station's cam_world_calib.json (calib-cams) from the same, unmoved cameras. Listens to the end-effector
pose only; never commands the arm: move it yourself (Desk guiding mode) between captures.
Keys (in the preview window, or typed in the terminal followed by Enter):
    ENTER  capture (or SPACE): waits until the arm is still, then ~5 frames per camera + the averaged end-effector pose
    d      delete the last capture
    q      solve, print the residuals and the scale check, write the run folder, then ask before overwriting the
           station's file

Good poses: spread over the workspace, rotations of about +-30 deg about all three axes (pure translations leave the
tag offset unsolvable), the tag seen by as many cameras as possible. The tag need not be centred on the flange:
T_ee_tag is solved too. From the 6th capture on, a quick solve prints the residuals after every capture.

Run folder <repo>/raw_data/calib/handeye_<mon><day>[_N]/: session.json, captures.json (tag corners per camera, ee
pose), pNN_<cam>.jpg, and the solved world_base_calib.json.
"""
import argparse
import json
import os
import time
from pathlib import Path

import cv2
import numpy as np

from calibrate import live, solve

TAG = {"dictionary": "DICT_APRILTAG_36h11", "id": 2, "size_mm": 38.75}   # the current tag (calib_dec1)
MIN_POSES = 6


def make_detector(dictionary):
    params = cv2.aruco.DetectorParameters()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    return cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)), params)


def find_tag(det, gray, tag_id):
    corners, ids, _ = det.detectMarkers(gray)
    if ids is None or tag_id not in ids.ravel():
        return None
    return corners[list(ids.ravel()).index(tag_id)].reshape(4, 2).astype(np.float64)


def observations(captures, K, dist, obj):
    """captures -> solver observations (one per pose and camera that saw the tag)."""
    obs = []
    for cap in captures:
        T_base_ee = solve.pose_to_T(cap["ee"]["position"], cap["ee"]["quat_xyzw"])
        for c, v in cap["cams"].items():
            if c not in K:
                continue
            uv = np.array(v["uv"])
            r = solve.pnp(obj, uv, K[c], dist[c], cv2.SOLVEPNP_IPPE_SQUARE)
            if r is not None:
                obs.append({"pose": cap["index"], "cam": c, "uv": uv, "T_cam_tag": r[0], "T_base_ee": T_base_ee})
    return obs


def solve_all(obs, K, dist, T_world_cam, obj, max_pos_mm):
    """Solve, drop observations whose camera/robot tag gap exceeds max_pos_mm, solve again.
    Returns (X, Y, rows, summary, dropped rows)."""
    X, Y, _, res = solve.handeye_solve(obs, K, dist, T_world_cam, obj)
    rows = solve.handeye_report(obs, T_world_cam, X, Y, res)
    bad = [i for i, r in enumerate(rows) if r["pos_mm"] > max_pos_mm]
    dropped = []
    if bad and len({o["pose"] for i, o in enumerate(obs) if i not in bad}) >= MIN_POSES:
        dropped = [rows[i] for i in bad]
        obs = [o for i, o in enumerate(obs) if i not in bad]
        X, Y, _, res = solve.handeye_solve(obs, K, dist, T_world_cam, obj)
        rows = solve.handeye_report(obs, T_world_cam, X, Y, res)
    return X, Y, rows, solve.handeye_summary(rows), dropped, obs


def finish(root, session, captures, cam_world, cam_world_path, max_pos_mm):
    K = {c: np.array(v["K"]) for c, v in cam_world["cameras"].items()}
    dist = {c: np.array(v["dist"]) for c, v in cam_world["cameras"].items()}
    T_world_cam = {c: np.array(v["T_world_cam"]) for c, v in cam_world["cameras"].items()}
    tag = session["tag"]
    obj = solve.tag_object_points(tag["size_mm"] / 1000.0)
    obs = observations(captures, K, dist, obj)
    if len({o["pose"] for o in obs}) < MIN_POSES:
        print(f"only {len({o['pose'] for o in obs})} poses with the tag seen: need at least {MIN_POSES}, nothing solved")
        return
    print(f"\nsolving {len(captures)} poses, {len(obs)} observations...")
    X, Y, rows, summ, dropped, obs = solve_all(obs, K, dist, T_world_cam, obj, max_pos_mm)
    if dropped:
        print(f"  dropped {len(dropped)} outliers (> {max_pos_mm} mm): "
              + ", ".join(f"#{r['pose']}/{r['cam']} {r['pos_mm']} mm" for r in dropped))
    print("\n  pose cam     rms px   pos mm  rot deg")
    for r in rows:
        print(f"  {r['pose']:>4} {r['cam']:<6} {r['rms_px']:>7.2f} {r['pos_mm']:>8.1f} {r['rot_deg']:>8.2f}")
    print(f"\n  all: {summ}")

    # scale check: a free scale on the camera translations; far from 1 = the board's square size was off
    Xs, Ys, s, res_s = solve.handeye_solve(obs, K, dist, T_world_cam, obj, fit_scale=True)
    scaled = {c: np.r_[np.c_[T[:3, :3], T[:3, 3:] * s], [[0, 0, 0, 1]]] for c, T in T_world_cam.items()}
    summ_s = solve.handeye_summary(solve.handeye_report(obs, scaled, Xs, Ys, res_s))
    sq = cam_world["board"]["square_mm"]
    print(f"  scale check: s = {s:.4f} -> board square {sq * s:.2f} mm instead of {sq} mm; residuals {summ_s}")
    if len({o["cam"] for o in obs}) < 2:
        print("  NOTE: the tag was seen by one camera only: s is not observable, ignore it")
    print(f"\n  T_base_world: table origin in the robot base frame {np.round(X[:3, 3], 4).tolist()} m, "
          f"robot base in the table frame {np.round(solve.inv(X)[:3, 3], 4).tolist()} m")
    print(f"  T_ee_tag: tag {np.round(Y[:3, 3] * 1000, 1).tolist()} mm from the end-effector frame, "
          f"rotated {solve.rot_deg(Y):.1f} deg")
    if summ["pos_mm_median"] > 5:
        print("  WARNING: median camera/robot gap > 5 mm: check the tag size, the pose topic, and that the cameras "
              "did not move since calib-cams")

    out = {
        "cam_world_calib": cam_world_path.name,
        "cam_world_sha256": live.file_sha256(cam_world_path),
        "T_base_world": X.tolist(),
        "handeye": {
            "base_frame": sorted({c["ee"]["frame_id"] for c in captures if c["ee"].get("frame_id")}),
            "sessions": [Path(root).name],
            "tag": tag,
            "T_ee_tag": {"shared": Y.tolist()},
            "residuals": summ, "per_observation": rows,
            "scale_check": {"s": round(s, 5), "square_mm_implied": round(sq * s, 3), "residuals": summ_s},
        },
    }
    live.write_json(Path(root) / "world_base_calib.json", out)
    print(f"wrote {Path(root) / 'world_base_calib.json'}")
    from deploy import config as cfg
    target = cfg.resolve(cfg.load()["cameras"]["world_base_calib"])
    if live.confirm(f"overwrite the station's {target}?"):
        target.write_text(json.dumps(out, indent=1))
        print(f"wrote {target}")


def main():
    from deploy import config as cfg
    from kinematics import contract

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--resolve", metavar="RUN_DIR", help="solve a saved run again (no cameras, no ROS)")
    ap.add_argument("--cam-world", default=None, help="cam_world_calib.json (default: station.yaml's)")
    ap.add_argument("--tag-id", type=int, default=TAG["id"])
    ap.add_argument("--tag-mm", type=float, default=TAG["size_mm"], help="MEASURED black-square edge of the tag")
    ap.add_argument("--dictionary", default=TAG["dictionary"])
    ap.add_argument("--frames", type=int, default=5, help="frames per camera per pose")
    ap.add_argument("--still-mm", type=float, default=0.5, help="arm counts as still below this spread")
    ap.add_argument("--still-deg", type=float, default=0.2)
    ap.add_argument("--still-s", type=float, default=0.5, help="over this many seconds")
    ap.add_argument("--wait-still-s", type=float, default=15.0, help="give up a capture if not still by then")
    ap.add_argument("--max-pos-mm", type=float, default=15.0, help="outlier threshold (camera/robot tag gap)")
    ap.add_argument("--fps", type=int, default=15)
    args = ap.parse_args()

    cam_world_path = Path(args.cam_world) if args.cam_world else cfg.resolve(cfg.load()["cameras"]["cam_world_calib"])
    cam_world = json.loads(cam_world_path.read_text())
    print(f"camera calibration: {cam_world_path} (from {cam_world.get('clip')})")

    if args.resolve:
        root = Path(args.resolve)
        session = json.loads((root / "session.json").read_text())
        captures = json.loads((root / "captures.json").read_text())
        finish(root, session, captures, cam_world, cam_world_path, args.max_pos_mm)
        return

    for c in contract.CAMERAS:
        if list(cam_world["cameras"].get(c, {}).get("size", [])) != list(live.SIZE):
            raise SystemExit(f"{cam_world_path}: camera {c} missing or not calibrated at {live.SIZE}")
    tag = {"dictionary": args.dictionary, "id": args.tag_id, "size_mm": args.tag_mm}
    det = make_detector(args.dictionary)
    obj = solve.tag_object_points(args.tag_mm / 1000.0)
    K = {c: np.array(cam_world["cameras"][c]["K"]) for c in contract.CAMERAS}
    dist = {c: np.array(cam_world["cameras"][c]["dist"]) for c in contract.CAMERAS}
    T_world_cam = {c: np.array(cam_world["cameras"][c]["T_world_cam"]) for c in contract.CAMERAS}

    print(f"listening on ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}: {contract.ARM_POSE}")
    arm = live.ArmListener(contract.ARM_POSE)
    print(f"opening {list(contract.CAMERAS)} at {live.SIZE[0]}x{live.SIZE[1]} (stop oak_node first)")
    try:
        cams = live.open_cameras(contract.CAMERAS, args.fps)
    except BaseException:
        arm.close()
        raise
    for n, c in cams.items():
        mx = cam_world["cameras"][n].get("mxid")
        if mx and mx != c.mxid:
            live.close_cameras(cams)
            arm.close()
            raise SystemExit(f"{n} is OAK {c.mxid}, the camera calibration's {n} is {mx}")
    root = live.run_dir("handeye")
    session = {"tag": tag, "cam_world_calib": str(cam_world_path), "frames_per_capture": args.frames,
               "pose_topic": contract.ARM_POSE,
               "still": {"mm": args.still_mm, "deg": args.still_deg, "s": args.still_s}}
    live.write_json(root / "session.json", session)
    captures, next_index = [], 0
    print(f"run folder {root}\nKeys (preview window, or the terminal + Enter): ENTER capture | d delete last | q solve and finish")

    def capture():
        nonlocal next_index
        deadline = time.time() + args.wait_still_s
        while True:
            ok, text = arm.still(args.still_s, args.still_mm, args.still_deg)
            if ok:
                break
            if time.time() > deadline:
                return print(f"  not captured: {text} for {args.wait_still_s:.0f} s")
            time.sleep(0.05)
        t0 = time.time()
        try:
            grabbed = {n: c.collect(t0, args.frames) for n, c in cams.items()}
        except RuntimeError as e:
            return print(f"  not captured: {e}")
        t1 = time.time()
        samples = arm.window(t0 - 0.05, t1 + 0.05)
        if len(samples) < 3:
            return print(f"  not captured: only {len(samples)} arm poses during the capture")
        p, q, mm, deg = live.pose_stats(samples)
        if mm > args.still_mm or deg > args.still_deg:
            return print(f"  not captured: the arm moved during the capture ({mm:.2f} mm, {deg:.3f} deg)")
        entry = {"index": next_index, "ee": {"frame_id": samples[-1][3], "position": p.round(6).tolist(),
                                             "quat_xyzw": q.round(8).tolist(), "spread_mm": round(mm, 3),
                                             "spread_deg": round(deg, 4), "n_msgs": len(samples)},
                 "cams": {}}
        for n, frames in grabbed.items():
            found = [t for t in (find_tag(det, cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), args.tag_id)
                                 for _, bgr, _ in frames) if t is not None]
            if len(found) >= max(3, len(frames) // 2 + 1):
                entry["cams"][n] = {"uv": np.median(np.stack(found), 0).round(3).tolist(), "n_frames": len(found)}
        if not entry["cams"]:
            return print("  not captured: no camera sees the tag")
        k = next_index
        captures.append(entry)
        next_index += 1
        for n, frames in grabbed.items():
            cv2.imwrite(str(root / f"p{k:02d}_{n}.jpg"), frames[0][1], [cv2.IMWRITE_JPEG_QUALITY, 92])
        live.write_json(root / "captures.json", captures)
        print(f"  pose {k:02d} ({len(captures)} total): ee {np.round(p, 3).tolist()} m, still {mm:.2f} mm, "
              f"tag seen by {list(entry['cams'])}")
        if entry["ee"]["frame_id"] != contract.ARM_FRAME:
            print(f"  WARNING: pose frame is {entry['ee']['frame_id']!r}, expected {contract.ARM_FRAME!r}")
        obs = observations(captures, K, dist, obj)
        if len({o["pose"] for o in obs}) >= MIN_POSES:
            try:
                *_, summ, dropped, _ = solve_all(obs, K, dist, T_world_cam, obj, args.max_pos_mm)
                print(f"  quick solve: {summ}" + (f", {len(dropped)} outliers" if dropped else ""))
            except Exception as e:  # noqa: BLE001
                print(f"  quick solve failed: {e}")

    try:
        while True:
            tiles = []
            for n, c in cams.items():
                f = c.latest()
                if f is None:
                    tiles.append(np.zeros((live.SIZE[1] // 2, live.SIZE[0] // 2, 3), np.uint8))
                    continue
                img = cv2.resize(f[1], (live.SIZE[0] // 2, live.SIZE[1] // 2))
                uv = find_tag(det, cv2.cvtColor(f[1], cv2.COLOR_BGR2GRAY), args.tag_id)
                if uv is not None:
                    cv2.polylines(img, [(uv / 2).astype(np.int32)], True, (0, 255, 0), 2)
                cv2.putText(img, f"{n}: {'tag' if uv is not None else 'no tag'}", (15, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2, cv2.LINE_AA)
                tiles.append(img)
            view = np.hstack(tiles)
            _, text = arm.still(args.still_s, args.still_mm, args.still_deg)
            cv2.putText(view, f"poses {len(captures)}  |  {text}", (15, view.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow("calibrate handeye", view)
            key = live.read_key()
            if key == "capture":
                print(f"capturing pose {next_index:02d}...", flush=True)
                capture()
            elif key == "delete":
                if captures:
                    e = captures.pop()
                    live.write_json(root / "captures.json", captures)
                    print(f"  deleted pose {e['index']:02d} ({len(captures)} left)")
            elif key == "quit":
                break
    finally:
        cv2.destroyAllWindows()
        live.close_cameras(cams)
        arm.close()
    finish(root, session, captures, cam_world, cam_world_path, args.max_pos_mm)


if __name__ == "__main__":
    main()
