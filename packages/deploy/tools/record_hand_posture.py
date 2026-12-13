"""Read the hand's posture while you shape it around an object (torque off), for a grasp file like
config/scripted_grasp_tin.yaml. Read-only: it only listens to the hand's joint states.

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e pose python tools/record_hand_posture.py [--seconds 2] [--radius 0.0325]
        [--skill config/skill_aria_tin.yaml] [--touching thumb,index,middle,ring] [--out config/scripted_grasp_x.yaml]
    # the Red Bull side grasp for the pour (can 51.6 mm across):
    ROS_DOMAIN_ID=7 pixi run --as-is -e pose python tools/record_hand_posture.py --skill config/skill_pour.yaml \
        --radius 0.0258 --touching thumb,index,middle,ring,pinky --out config/scripted_grasp_redbull.yaml

1. Station running, policy idle. GUI: Hand "Torque off".
2. Hold the object against the hand the way it should be grasped (for a can: upright as the hand will meet it,
   tilted like the demonstrated palm; the pour's side grasp: the can across the palm, pinky towards its bottom),
   close the fingers around it by hand, thumb opposite the fingers.
3. Run this: it averages the joints over --seconds and prints
   - `joints_deg` for the `grasp:` posture (the fingers should rest on the object: squeeze_deg presses further),
   - `object_in_palm_m`: the axis of a round object (--radius) fitted to the fingertips that touch it, its
     direction taken from the skill (the can stands upright at the grasp: a pick skill's palm tilt, or a pour
     skill's grasp.palm_R), the point on it at the fingertips' mean height (the grasp height). For a box this fit
     means nothing: measure it instead.
   - how far every finger joint and tip is from the fitted can's surface (negative = inside it: the hand model and
     the can disagree there, or that finger doesn't touch).
   With --out it also writes a grasp file: that `grasp` and object_in_palm_m, the `open` posture of --open-from.
4. "Torque on" only after letting go of the hand's fingers (torque comes back at the commanded posture).
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

DEPLOY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DEPLOY), str(DEPLOY.parent)]
from deploy.policies.scripted_pick import FINGERS, palm_rotation  # noqa: E402
from kinematics import contract, hand  # noqa: E402
from kinematics.orca_kinematics import OrcaHand  # noqa: E402


def fit_axis(tips, up, r):
    """Point c on a line along `up` (unit) whose distance to every tip is r, least squares (2D in the plane normal
    to up), at the tips' mean height along up."""
    from scipy.optimize import least_squares
    a = np.cross(up, [1.0, 0, 0] if abs(up[0]) < 0.9 else [0, 1.0, 0])
    a /= np.linalg.norm(a)
    b = np.cross(up, a)
    P = np.stack([tips @ a, tips @ b], 1)
    res = least_squares(lambda x: np.linalg.norm(P - x, axis=1) - r, P.mean(0))
    c2 = res.x
    return c2[0] * a + c2[1] * b + (tips @ up).mean() * up, np.abs(res.fun)


def can_axis_in_palm(skill):
    """The upright can's axis in the palm frame at the grasp, from a pick skill (pitch / roll) or a pour skill
    (palm_R: the palm's axes in a frame with z up)."""
    k = skill["grasp"]
    if "palm_R" in k:
        return np.asarray(k["palm_R"], dtype=np.float64).T @ np.array([0, 0, 1.0])
    return palm_rotation(0.0, np.deg2rad(k["pitch_deg"]), np.deg2rad(k["roll_deg"])).T @ np.array([0, 0, 1.0])


def report(q, skill, radius, touching, model=None):
    """-> (joints_deg, object_in_palm_m, lines to print) for the posture q (17, rad)."""
    model = model or OrcaHand()
    deg = {n: round(float(np.degrees(v)), 2) for n, v in zip(hand.JOINT_NAMES, q) if n != "wrist"}
    up = can_axis_in_palm(skill)
    names = [f.strip() for f in touching.split(",")]
    bad = [f for f in names if f not in FINGERS]
    if bad:
        raise SystemExit(f"--touching: {bad} are not fingers ({', '.join(FINGERS)})")
    tips = np.array([model.finger_points(f, q)[-1] for f in names])
    c, res = fit_axis(tips, up, radius)
    lines = [f"object_in_palm_m: {np.round(c, 4).tolist()}   # fitted to {', '.join(names)}: tips "
             f"{', '.join(f'{1e3 * x:.0f}' for x in res)} mm off a {1e3 * radius:.1f} mm radius",
             f"# can axis in the palm frame {np.round(up, 2).tolist()} (x index->pinky, y out of the palm, z fingers)",
             "# distance from the can's surface, mm (joints from the knuckle out, last = tip; < 0 = inside the can):"]
    for f in FINGERS:
        P = model.finger_points(f, q)
        d = np.linalg.norm(np.cross(P - c, up), axis=1) - radius
        lines.append(f"#   {f:6s} " + " ".join(f"{1e3 * x:+5.0f}" for x in d) + ("   (touching)" if f in names else ""))
    return deg, c, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--radius", type=float, default=0.0325, help="the object's radius, m (tin can: 0.0325, "
                                                                 "Red Bull: 0.0258)")
    ap.add_argument("--skill", default="config/skill_aria_tin.yaml",
                    help="for the can's axis in the hand: a pick skill (palm tilt) or a pour skill (grasp.palm_R)")
    ap.add_argument("--touching", default="thumb,index,middle,ring", help="fingertips that rest on the object")
    ap.add_argument("--out", help="write a grasp file (refuses to overwrite one unless --force)")
    ap.add_argument("--open-from", default="config/scripted_grasp_tin.yaml",
                    help="--out: the `open` posture is copied from this grasp file")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.out and (DEPLOY / a.out).exists() and not a.force:
        raise SystemExit(f"{a.out} exists: --force to overwrite")
    skill = yaml.safe_load((DEPLOY / a.skill).read_text())

    import rclpy
    from sensor_msgs.msg import JointState
    rclpy.init()
    node = rclpy.create_node("posture_reader")
    got = []
    node.create_subscription(JointState, contract.HAND_STATE, lambda m: got.append(hand.reorder(m.name, m.position)), 10)
    t0 = time.time()
    while time.time() - t0 < a.seconds or not got:
        rclpy.spin_once(node, timeout_sec=0.1)
        if time.time() - t0 > a.seconds + 10:
            raise SystemExit(f"no {contract.HAND_STATE}: is hand_node running?")
    node.destroy_node()
    rclpy.try_shutdown()
    Q = np.array(got)
    q = np.nanmean(Q, 0)
    spread = np.degrees(np.nanmax(np.ptp(Q, 0)))
    deg, c, lines = report(q, skill, a.radius, a.touching)
    print(f"# {len(Q)} readings over {a.seconds:.1f} s, largest joint change {spread:.1f} deg (hold still: < 2)")
    print("grasp:\n  joints_deg: " + yaml.safe_dump(deg, default_flow_style=True, width=110).strip())
    print("\n".join(lines))
    if a.out:
        write(DEPLOY / a.out, deg, c, a, lines, spread, len(Q))


def write(path, deg, c, a, lines, spread, n):
    opened = yaml.safe_load((DEPLOY / a.open_from).read_text())["open"]
    text = (f"# Grasp file for deploy/policies/scripted_pick.py, written by tools/record_hand_posture.py on "
            f"{time.strftime('%Y-%m-%d %H:%M')}: the hand shaped around the object by hand (torque off), {n} readings, "
            f"largest joint change {spread:.1f} deg.\n"
            f"# --skill {a.skill} --radius {a.radius} --touching {a.touching}. `open` copied from {a.open_from}.\n"
            "# Joints in deg (kinematics.hand.JOINT_NAMES; the wrist is ignored, it stays at policy.retarget.wrist_deg).\n"
            "# object_in_palm_m: the object's centre in the palm frame when grasped (+x index -> pinky, +y out of the\n"
            "# palm, +z along the fingers).\n"
            + "".join(line.replace("object_in_palm_m:", "# fit:") + "\n" for line in lines[:1])
            + "\n".join(line for line in lines[1:]) + "\n"
            + f"object_in_palm_m: {np.round(c, 4).tolist()}\n"
            + "open:\n  joints_deg: " + yaml.safe_dump(opened["joints_deg"], default_flow_style=True, width=110).strip()
            + "\ngrasp:\n  joints_deg: " + yaml.safe_dump(deg, default_flow_style=True, width=110).strip() + "\n")
    path.write_text(text)
    print(f"written to {path}")


if __name__ == "__main__":
    main()
