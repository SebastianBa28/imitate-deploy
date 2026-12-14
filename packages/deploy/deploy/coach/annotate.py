"""Frames for the VLM coach: a camera image with the cube, tray, palm and the base +y / +z axes drawn on it, and a
zoomed crop around the cube (no ROS, no Qt; OpenCV only).

The axes are what lets the model answer in the robot's frame: from the cube centre, a 3 cm arrow along base +y
(magenta, "+y 3cm") and one along +z (cyan, "+z"). pre_offset_y > 0 moves the palm toward the +y arrow's tip.

One oblique camera cannot tell height from depth: both stations cameras look 60-65 % along base y, so a palm that is
off in y (farther from the camera) looks "higher" in the image, and the model called it a z error (2026-12-14). So the
palm's height and its lateral position are drawn apart: a thin white line from the palm centre straight down (base z)
to the cube centre's height, ending in a white square (the palm's "shadow"), and a thin white line from the cube
centre to that square. Drop line = height above the cube centre; cube cross -> square = lateral error.
"""
import cv2
import numpy as np

from deploy.station.overlays import project_base

CUBE, TRAY = (30, 140, 255), (255, 150, 40)        # BGR
PALM, TIPS = (255, 255, 255), (0, 215, 255)
AX_Y, AX_Z = (255, 0, 255), (255, 255, 0)
AXIS_M = 0.03


def _uv(cam, P, sx, sy):
    uv = project_base(cam, np.asarray(P, np.float64).reshape(-1, 3))
    return uv * (sx, sy)


def _pt(uv):
    return int(round(uv[0])), int(round(uv[1]))


def _arrow(img, cam, origin, d, color, label, sx, sy, thick):
    uv = _uv(cam, [origin, origin + d], sx, sy)
    if np.isfinite(uv).all():
        cv2.arrowedLine(img, _pt(uv[0]), _pt(uv[1]), color, thick, cv2.LINE_AA, tipLength=0.25)
        cv2.putText(img, label, _pt(uv[1] + (4, -4)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * thick / 2, color, max(1, thick // 2),
                    cv2.LINE_AA)


def annotate(rgb, cam, data, header="", crop_px=320):
    """rgb: (H, W, 3) uint8 RGB as published; cam: CameraModel; data: objects=(t, stamp, xyz, obj_id) | None,
    arm_pos, arm_quat, hand_q | None, robot_hand. -> (full BGR, crop BGR | None, cube centre uv | None)."""
    img = cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR)
    H, W = img.shape[:2]
    sx, sy = W / cam.size[0], H / cam.size[1]
    thick = max(2, int(round(W / 400)))
    cube_c, cube_uv, palm_c = None, None, None
    obj = data.get("objects")
    if obj is not None:
        xyz, ids = np.asarray(obj[2], np.float64), np.asarray(obj[3])
        for k, color in ((0, CUBE), (1, TRAY)):
            P = xyz[(ids == k) & np.isfinite(xyz).all(1)]
            if not len(P):
                continue
            uv = _uv(cam, P, sx, sy)
            for u in uv[np.isfinite(uv).all(1)][:: (1 if k == 0 else 3)]:
                cv2.circle(img, _pt(u), 1, color, -1, cv2.LINE_AA)
            if k == 0:
                cube_c = P.mean(0)
                c = _uv(cam, cube_c, sx, sy)[0]
                if np.isfinite(c).all():
                    cube_uv = c
                    cv2.drawMarker(img, _pt(c), color, cv2.MARKER_CROSS, 14, thick, cv2.LINE_AA)
    pos, quat, q, rh = data.get("arm_pos"), data.get("arm_quat"), data.get("hand_q"), data.get("robot_hand")
    if pos is not None and quat is not None and q is not None and rh is not None:
        kp = rh.keypoints(pos, quat, q, human=False)            # 5 tips, wrist, index knuckle, pinky knuckle
        uv = _uv(cam, kp, sx, sy)
        tri = uv[5:8]
        if np.isfinite(tri).all():
            cv2.polylines(img, [np.round(tri).astype(np.int32)], True, PALM, thick, cv2.LINE_AA)
            palm_c = kp[5:8].mean(0)
            pc = _uv(cam, palm_c, sx, sy)[0]
            if np.isfinite(pc).all():
                cv2.circle(img, _pt(pc), 3 * thick, PALM, thick, cv2.LINE_AA)
        for u in uv[:5]:
            if np.isfinite(u).all():
                cv2.circle(img, _pt(u), 2 * thick, TIPS, -1, cv2.LINE_AA)
    if cube_c is not None and palm_c is not None:
        shadow = np.array([palm_c[0], palm_c[1], cube_c[2]])     # straight below/above the palm, at the cube's height
        uv = _uv(cam, [palm_c, shadow, cube_c], sx, sy)
        if np.isfinite(uv).all():
            t = max(1, thick // 2)
            cv2.line(img, _pt(uv[0]), _pt(uv[1]), PALM, t, cv2.LINE_AA)          # height
            cv2.line(img, _pt(uv[2]), _pt(uv[1]), PALM, t, cv2.LINE_AA)          # lateral error
            r = 2 * thick
            cv2.rectangle(img, (_pt(uv[1])[0] - r, _pt(uv[1])[1] - r), (_pt(uv[1])[0] + r, _pt(uv[1])[1] + r), PALM, -1)
            cv2.rectangle(img, (_pt(uv[1])[0] - r, _pt(uv[1])[1] - r), (_pt(uv[1])[0] + r, _pt(uv[1])[1] + r), (0, 0, 0), 1)
    if cube_c is not None:
        _arrow(img, cam, cube_c, np.array([0, AXIS_M, 0]), AX_Y, "+y 3cm", sx, sy, thick)
        _arrow(img, cam, cube_c, np.array([0, 0, AXIS_M]), AX_Z, "+z", sx, sy, thick)
    crop = None
    if cube_uv is not None:
        r = max(48, int(0.22 * min(W, H)))
        u, v = int(cube_uv[0]), int(cube_uv[1])
        x0, y0 = max(0, u - r), max(0, v - r)
        x1, y1 = min(W, u + r), min(H, v + r)
        if x1 - x0 > 16 and y1 - y0 > 16:
            crop = cv2.resize(img[y0:y1, x0:x1], (crop_px, crop_px), interpolation=cv2.INTER_CUBIC)
    if header:
        cv2.rectangle(img, (0, 0), (W, 26), (0, 0, 0), -1)
        cv2.putText(img, header, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img, crop, cube_uv


def downscale(img, max_side=1024):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
