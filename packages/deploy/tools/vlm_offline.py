"""The VLM coach without ROS or the robot: one decision on frames saved earlier (or synthetic ones).

  # the real model on the frames of a logged attempt (ANTHROPIC_API_KEY set): prompt, answer and verdict printed
  python tools/vlm_offline.py --frames runs/vlm/case1/vlm/attempt_1 --param pre_offset_y=0.0
  # plumbing only: synthetic frames (cube, palm 1.5 cm off in +y, axes), provider fake
  python tools/vlm_offline.py --synthetic --provider fake
  # the fixed-order baseline's first two proposals
  python tools/vlm_offline.py --synthetic --method fixed

Logs go to <runs_dir>/offline/ (like a GUI case).
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from deploy.coach.annotate import annotate  # noqa: E402
from deploy.coach.session import CoachSession  # noqa: E402
from deploy.vision.camera_model import CameraModel  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class _FakeHand:
    """keypoints() like kinematics RobotHand: palm triangle 4 cm above the given centre, fingertips around it."""
    def __init__(self, centre):
        self.c = np.asarray(centre, float)

    def keypoints(self, pos, quat, q, human=False):
        c = self.c
        tips = c + np.array([[-0.03, 0.02, -0.02], [-0.01, 0.04, -0.02], [0.0, 0.045, -0.02], [0.01, 0.04, -0.02],
                             [0.025, 0.035, -0.02]])
        palm = c + np.array([[0.0, -0.03, 0.04], [-0.02, 0.015, 0.04], [0.02, 0.015, 0.04]])
        return np.vstack([tips, palm])


def synthetic_frames(n=5, offset_y=0.015):
    """Frames of a fake attempt: a grey table, the cube at (0.5, 0, 0), the palm approaching it 1.5 cm off in +y."""
    W, H = 640, 480
    K = np.array([[600.0, 0, W / 2], [0, 600.0, H / 2], [0, 0, 1]])
    T_base_cam = np.eye(4)                         # camera 60 cm above the cube, looking down, image u ~ base +y
    T_base_cam[:3, :3] = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]], float)
    T_base_cam[:3, 3] = [0.5, 0.0, 0.6]
    cam = CameraModel("fake", K, np.zeros(5), (W, H), T_base_cam)
    rng = np.random.default_rng(0)
    cube = np.array([0.5, 0.0, 0.0]) + rng.uniform(-0.02, 0.02, (200, 3)) * [1, 1, 0] + [0, 0, 0.02]
    tray = np.array([0.5, 0.2, 0.0]) + rng.uniform(-0.08, 0.08, (300, 3)) * [1, 1, 0]
    xyz = np.vstack([cube, tray])
    ids = np.r_[np.zeros(200, int), np.ones(300, int)]
    out = []
    for i, s in enumerate(np.linspace(0, 1, n)):
        img = np.full((H, W, 3), 170, np.uint8)
        P = cam.from_base(cube)
        uv = cam.project(P)
        u0, v0 = np.nanmin(uv, 0).astype(int)
        u1, v1 = np.nanmax(uv, 0).astype(int)
        cv2.rectangle(img, (u0, v0), (u1, v1), (200, 60, 30), -1)           # the "real" cube (RGB)
        centre = np.array([0.5, offset_y, 0.25 - 0.2 * s])
        data = {"objects": (0, 0, xyz, ids), "arm_pos": np.zeros(3), "arm_quat": np.array([0, 0, 0, 1.0]),
                "hand_q": np.zeros(17), "robot_hand": _FakeHand(centre)}
        full, crop, _ = annotate(img, cam, data, f"synthetic t={2.0 * i:.1f}s")
        out.append((full, crop, 2.0 * i, "onset" if i == n - 2 else "auto", "closing" if i >= n - 2 else "open"))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=str(ROOT / "config/vlm_coach.yaml"))
    ap.add_argument("--frames", help="a folder of annotated .jpg frames (e.g. an attempt_<k> folder)")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--method", default="vlm", choices=["vlm", "fixed"])
    ap.add_argument("--provider", help="override vlm.provider (fake = no network)")
    ap.add_argument("--param", action="append", default=[], help="start value, e.g. pre_offset_y=0.0 (SI units)")
    ap.add_argument("--decisions", type=int, default=1)
    a = ap.parse_args()
    conf = yaml.safe_load(Path(a.config).read_text())
    if a.provider:
        conf.setdefault("vlm", {})["provider"] = a.provider
    if conf.get("reference_dir"):
        conf["reference_dir"] = str(ROOT / conf["reference_dir"])
    runs = ROOT / conf.get("runs_dir", "runs/vlm") / "offline"
    s = CoachSession(conf, runs)
    start = {"close_above": 0.5, "pre_offset_y": 0.0, "pre_offset_z": 0.0}
    for kv in a.param:
        k, v = kv.split("=")
        start[k] = float(v)
    s.new_case("synthetic" if a.synthetic else Path(a.frames).name, a.method, start)
    print("case dir:", s.dir)
    for d in range(a.decisions):
        if a.synthetic:
            for full, crop, t, why, hand in synthetic_frames():
                s.add_frame(full, crop, t, why, hand)
        else:
            for i, p in enumerate(sorted(q for q in Path(a.frames).glob("*.jpg") if not q.stem.endswith("_crop"))):
                cp = p.with_name(p.stem + "_crop.jpg")
                why = p.stem.split("_", 1)[1] if "_" in p.stem else "auto"
                s.add_frame(cv2.imread(str(p)), cv2.imread(str(cp)) if cp.exists() else None, float(i), why)
        s.end_attempt("fail")
        if not s.can_propose():
            break
        rec = s.decide()
        print(f"\ndecision {rec['decision']} ({rec['latency_s']} s): {rec['verdict']}")
        print("answer:", (rec.get("raw") or rec.get("error") or "")[:1500])
        if s.case["done"]:
            break
    print("\nresult:", s.case["result"] or "open", "· settings now", s._fmt(s.case["params"]))


if __name__ == "__main__":
    main()
