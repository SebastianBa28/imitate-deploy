"""Read the hand's posture while you shape it around an object (torque off), for a grasp file like
config/scripted_grasp_tin.yaml. Read-only: it only listens to the hand's joint states.

    cd packages/deploy
    ROS_DOMAIN_ID=7 pixi run --as-is -e pose python tools/record_hand_posture.py [--seconds 2] [--radius 0.0325]
        [--skill config/skill_aria_tin.yaml] [--touching thumb,index,middle,ring]

1. Station running, policy idle. GUI: Hand "Torque off".
2. Hold the object against the hand the way it should be grasped (for a can: upright as the hand will meet it,
   tilted like the demonstrated palm), close the fingers around it by hand, thumb opposite the fingers.
3. Run this: it averages the joints over --seconds and prints
   - `joints_deg` for the `grasp:` posture (the fingers should rest on the object: squeeze_deg presses further),
   - `object_in_palm_m`: the axis of a round object (--radius) fitted to the fingertips that touch it, its
     direction taken from the skill's palm tilt (the can stands upright), the point on it at the fingertips' mean
     height (the grasp height). For a box this fit means nothing: measure it instead.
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


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--seconds", type=float, default=2.0)
    ap.add_argument("--radius", type=float, default=0.0325, help="the object's radius, m (tin can: 0.0325)")
    ap.add_argument("--skill", default="config/skill_aria_tin.yaml", help="for the palm tilt (the can's axis)")
    ap.add_argument("--touching", default="thumb,index,middle,ring", help="fingertips that rest on the object")
    a = ap.parse_args()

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
    deg = {n: round(float(np.degrees(v)), 2) for n, v in zip(hand.JOINT_NAMES, q) if n != "wrist"}
    print(f"# {len(Q)} readings over {a.seconds:.1f} s, largest joint change {spread:.1f} deg (hold still: < 2)")
    print("grasp:\n  joints_deg: " + yaml.safe_dump(deg, default_flow_style=True, width=110).strip())

    k = yaml.safe_load((DEPLOY / a.skill).read_text())["grasp"]
    up = palm_rotation(0.0, np.deg2rad(k["pitch_deg"]), np.deg2rad(k["roll_deg"])).T @ np.array([0, 0, 1.0])
    model = OrcaHand()
    names = [f.strip() for f in a.touching.split(",")]
    tips = np.array([model.finger_points(f, q)[-1] for f in names if f in FINGERS])
    c, res = fit_axis(tips, up, a.radius)
    print(f"object_in_palm_m: {np.round(c, 4).tolist()}   # fitted to {', '.join(names)}: tips "
          f"{', '.join(f'{1e3 * x:.0f}' for x in res)} mm off a {1e3 * a.radius:.1f} mm radius")


if __name__ == "__main__":
    main()
