"""Luxonis OAK-D Pro through depthai 2.x.

Colour: the IMX378's 2x2-binned full-sensor mode, 1352x1012 (4:3, the whole field of view: ~63 x 50 deg, vs
~63 x 38 deg in the 16:9 1080p mode used until 2026-12-07), resized on the host to `width` x `height`. Autofocus
is off: the lens is held at `lens` (station.yaml cameras.lens, found and measured with tools/focus_probe.py (debug branch)) or,
without one, at the factory-calibrated position. The factory intrinsics are for the factory position; refocusing
changes the focal length a little, so `K` is the factory K with fx, fy times `focal_scale` (measured by the probe;
principal point and distortion kept), and the camera gets the same K for the depth alignment.
Depth: the 640x400 mono pair, aligned to the colour on the camera at `width` x `height`. Tested on the station's OAK-D Pro (2026-12-07): 30 fps synced colour + depth;
the 12 MP mode gives the same field of view at only ~18 fps, and depth alignment needs a width that is a multiple of
16 (other sizes kill the stream). Colour and depth are paired by capture time on the camera. No ROS here (oak_node
wraps it).
"""
from datetime import timedelta
from fractions import Fraction

SENSOR_W, SENSOR_H = 1352, 1012          # THE_1352X1012: the full sensor, 2x2 binned
MAX_W, MAX_H = 1344, 1008                # largest 4:3 size with a width that is a multiple of 16


def assign(names, pinned, connected):
    """{name: MxId}. pinned: {name: MxId or None}. connected: MxIds of the connected OAKs.
    Pinned names take their unit; the others take the remaining units in MxId order (the recorder's rule,
    so a name means the same unit as in the calibration as long as the same cameras are plugged in)."""
    connected = sorted(connected)
    out, missing = {}, []
    for name in names:
        mxid = (pinned or {}).get(name)
        if mxid:
            if mxid not in connected:
                missing.append(f"{name} (MxId {mxid})")
            out[name] = mxid
    free = [m for m in connected if m not in out.values()]
    for name in names:
        if name not in out:
            if free:
                out[name] = free.pop(0)
            else:
                missing.append(name)
    if missing:
        raise RuntimeError(f"OAK camera not found for {', '.join(missing)}: connected MxIds {connected or 'none'}. "
                           "Is every camera plugged in (USB 3), and not open in another program?")
    return out


def check_size(width, height):
    """Output sizes: 4:3, width a multiple of 16 (depth alignment), at most MAX_W x MAX_H (e.g. 960x720)."""
    if Fraction(width, height) != Fraction(4, 3) or width % 16 or width > MAX_W:
        raise ValueError(f"cameras.width/height {width}x{height} must be 4:3 with the width a multiple of 16, "
                         f"at most {MAX_W}x{MAX_H} (e.g. 960x720)")


class OakCamera:
    """One opened OAK. queue.tryGet() returns a group with "rgb" (BGR ImgFrame) and "depth" (uint16 mm)."""

    def __init__(self, mxid, width, height, fps, ir_projector_ma=0, lens=None, focal_scale=1.0):
        import depthai as dai

        check_size(width, height)
        # depthai 2.32 needs a DeviceInfo from a device search, not one built from the MxId
        info = next((d for d in dai.Device.getAllAvailableDevices() if d.getMxId() == mxid), None)
        if info is None:
            raise RuntimeError(f"OAK {mxid} not found (unplugged, or open in another program?)")
        self.device = dai.Device(info, maxUsbSpeed=dai.UsbSpeed.SUPER)
        self.mxid, self.width, self.height = mxid, width, height
        self.usb = str(self.device.getUsbSpeed()).rsplit(".", 1)[-1]
        calib = self.device.readCalibration()
        a = dai.CameraBoardSocket.CAM_A
        self.lens_factory = calib.getLensPosition(a)
        self.lens = int(lens) if lens is not None else self.lens_factory
        if not 0 <= (self.lens or 0) <= 255:
            raise ValueError(f"OAK {mxid}: lens position {self.lens} outside 0..255")

        p = dai.Pipeline()
        self.focal_scale = float(focal_scale)
        if self.focal_scale != 1.0:
            # refocused lens: give the camera the scaled colour intrinsics too, so the depth is aligned with them
            K0, w0, h0 = calib.getDefaultIntrinsics(a)
            K0[0][0] *= self.focal_scale
            K0[1][1] *= self.focal_scale
            calib.setCameraIntrinsics(a, K0, w0, h0)
            calib.setLensPosition(a, self.lens)
            p.setCalibrationData(calib)
        rgb = p.create(dai.node.ColorCamera)
        rgb.setBoardSocket(a)
        rgb.setResolution(dai.ColorCameraProperties.SensorResolution.THE_1352X1012)
        rgb.setFps(fps)
        if self.lens:   # autofocus would change the intrinsics on the fly: hold the lens still
            rgb.initialControl.setManualFocus(self.lens)
        monos = []
        for sock in (dai.CameraBoardSocket.CAM_B, dai.CameraBoardSocket.CAM_C):
            m = p.create(dai.node.MonoCamera)
            m.setBoardSocket(sock)
            m.setResolution(dai.MonoCameraProperties.SensorResolution.THE_400_P)
            m.setFps(fps)
            monos.append(m)
        st = p.create(dai.node.StereoDepth)
        st.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DEFAULT)
        st.initialConfig.setMedianFilter(dai.StereoDepthProperties.MedianFilter.KERNEL_7x7)
        st.setLeftRightCheck(True)       # fewer wrong depths at occlusion edges (fingers)
        st.setExtendedDisparity(False)   # True halves the min depth (~35 -> ~20 cm) but costs fps and the median filter
        st.setSubpixel(True)
        st.setDepthAlign(a)
        st.setOutputSize(width, height)  # the colour's field of view at this size (width: multiple of 16)
        monos[0].out.link(st.left)
        monos[1].out.link(st.right)
        sync = p.create(dai.node.Sync)   # pairs colour and depth by capture time on the camera
        sync.setSyncThreshold(timedelta(milliseconds=17))
        rgb.isp.link(sync.inputs["rgb"])
        st.depth.link(sync.inputs["depth"])
        xout = p.create(dai.node.XLinkOut)
        xout.setStreamName("sync")
        sync.out.link(xout.input)
        self.device.startPipeline(p)
        if ir_projector_ma:
            self.device.setIrLaserDotProjectorBrightness(float(ir_projector_ma))
        self.queue = self.device.getOutputQueue("sync", maxSize=4, blocking=False)

        self.K = calib.getCameraIntrinsics(a, width, height)   # 3x3 nested list; fx, fy x focal_scale (see docstring)
        self.coeffs = list(calib.getDistortionCoefficients(a))[:8]          # k1 k2 p1 p2 k3 k4 k5 k6
        self.product = calib.getEepromData().productName or "OAK"

    def bgr(self, img_frame):
        """The colour of a synced group (group["rgb"]) as BGR at width x height (the camera sends SENSOR_W x
        SENSOR_H: the same field of view, resized here; K is for width x height)."""
        import cv2
        img = img_frame.getCvFrame()
        if img.shape[1] != self.width or img.shape[0] != self.height:
            img = cv2.resize(img, (self.width, self.height), interpolation=cv2.INTER_AREA)
        return img

    def close(self):
        self.device.close()


def lens_for(conf, name):
    """{"lens": position or None (factory), "focal_scale": float} for camera `name` from station.yaml `cameras`."""
    e = (conf.get("lens") or {}).get(name)
    if e is None:
        return {"lens": None, "focal_scale": 1.0}
    if not isinstance(e, dict) or "position" not in e or "focal_scale" not in e:
        raise ValueError(f"station.yaml cameras.lens.{name} must be {{position: N, focal_scale: S}} "
                         "(both printed by tools/focus_probe.py (debug branch))")
    return {"lens": int(e["position"]), "focal_scale": float(e["focal_scale"])}


def connected_mxids():
    import depthai as dai
    return [d.getMxId() for d in dai.Device.getAllAvailableDevices()]
