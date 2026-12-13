"""Dry run of the pick and place from one Aria demonstration (deploy/policies/scripted_pick.py): no robot, ROS or GPU.

    cd packages/deploy
    python tools/scripted_dryrun.py            # needs numpy, pyyaml (scipy: also checks that the Panda can reach)

Plays the policy at policy.hz against a fake arm (follows its command with a lag), hand and tracker, over the cube and
box poses of the 96 lab demos (tools/scripted_layouts.json: per demo [x, y, z, yaw deg] of cube and box, base frame;
the box's height is taken as the real table, the cube is really on it but tracked at its recorded height),
The fake arm lags and then settles ARM_OFF_M / ARM_OFF_DEG off its command, steadily, as the real one does.
Then over failures and the required comparison (both items moved 5-10 cm from a nominal layout: the Aria method against
fixed waypoints). The cube follows the hand once the fingers have closed with it at the grasp point: this checks
the logic, the geometry and (scipy) the reach, NOT whether the real fingers hold the cube.
"""
import json
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DEPLOY), str(DEPLOY.parent)]
from deploy import config as cfg  # noqa: E402
from deploy.policies.base import ObjectPoints, Observation  # noqa: E402
from deploy.policies.scripted_pick import PHASES, RunFailed, ScriptedPickPolicy, rot_deg, slerp  # noqa: E402
from kinematics import hand  # noqa: E402
from kinematics.arm_kinematics import Panda  # noqa: E402
from kinematics.transforms import matrix_to_quat, pose_to_matrix, quat_to_matrix  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

CONF = cfg.load(DEPLOY / os.environ.get("IMITATE_DEPLOY_CONFIG", "config/station_scripted.yaml"))
CONF["policy"]["scripted"]["runs_file"] = None
ARM_OFF_M, ARM_OFF_DEG = 0.012, 8.0           # the real arm's steady error (2026-12-12: 6-13 mm / 3-10 deg)
ARM_OFF_DIR = np.array([-0.6, 0.3, 0.74]) / np.linalg.norm([-0.6, 0.3, 0.74])
ARM_OFF_AXIS = np.array([0.3, 1.0, 0.2]) / np.linalg.norm([0.3, 1.0, 0.2])
HOME_J = np.deg2rad([2.8, -8.8, -6.9, -144.8, -3.7, 74.5, -1.4])       # station.yaml arm.home
J_LO, J_HI = np.deg2rad([-166, -101, -166, -176, -166, -1, -166]), np.deg2rad([166, 101, 166, -4, 166, 215, 166])


def pose(p):
    T = np.eye(4)
    a = np.deg2rad(p[3])
    T[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    T[:3, 3] = p[:3]
    return T


def settle(pos, quat, cmd_pos, cmd_quat):
    """One tick of the fake arm: it lags towards its command and settles ARM_OFF_M / ARM_OFF_DEG off it, steadily (the
    real arm, 2026-12-12: 1-2 s of lag, then 6-13 mm / 3-10 deg that stay)."""
    R_off = Rotation.from_rotvec(np.deg2rad(ARM_OFF_DEG) * ARM_OFF_AXIS).as_matrix()
    tgt_p = cmd_pos + ARM_OFF_M * ARM_OFF_DIR
    tgt_q = matrix_to_quat(R_off @ quat_to_matrix(cmd_quat))
    return pos + 0.3 * (tgt_p - pos), slerp(quat, tgt_q, 0.3)


def simulate(policy, cube, box, fail=None, preview=False, max_s=180.0, bias=0.0, registered_s=None):
    """bias: how far above (below: < 0) its real place the tracker sees the cube (m); registered_s: the tracker
    registered the scene this long before Start ("Track objects"). -> (outcome, list of (phase, commanded flange T),
    cube pose at the end)."""
    home = np.asarray(CONF["arm"]["home"], dtype=float)
    pos, quat, q = home[:3].copy(), home[3:].copy(), hand.NEUTRAL_RAD.copy()
    cube, dt, held, misses = cube.copy(), 1.0 / CONF["policy"]["hz"], None, 0
    ids = np.concatenate([np.full(len(m), k) for k, m in enumerate(policy.mesh)])
    path, t = [], 100.0
    t_start, ready = t, None             # ready: when the fake tracker has found the objects again
    reg_t = None
    if registered_s is not None:
        ready, reg_t = t - registered_s, t - registered_s
    inits, dragged_at = [], 0.0

    def observe():
        xyz = np.concatenate([m @ T[:3, :3].T + T[:3, 3] for m, T in zip(policy.mesh, (cube, box))])
        xyz[ids == 0, 2] += bias
        if ready is None or t < ready:
            return Observation(t=t, hand_q=q.copy(), arm_pos=pos.copy(), arm_quat=quat.copy(), tracker_registered_t=reg_t,
                               objects=ObjectPoints(xyz=xyz + 0.1, obj_id=ids, t=min(t, t_start)))   # the old scene's
        if fail == "miss, dragged" and misses and not (ready and ready > dragged_at):
            xyz[ids == 0, 0] += 0.03                       # the tracker stays where the hand dragged it, until init
        if fail == "lost":
            xyz[:] = np.nan
        elif fail == "moving":
            xyz[ids == 0] += [0.03 * (t - t_start), 0, 0]
        return Observation(t=t, hand_q=q.copy(), arm_pos=pos.copy(), arm_quat=quat.copy(), tracker_registered_t=reg_t,
                           objects=ObjectPoints(xyz=xyz, obj_id=ids, t=t))

    policy.previewing = preview
    try:
        policy.reset(observe())
        while not policy.finished and t - t_start < max_s:
            ph = policy.phase
            act = policy.act(observe())
            if policy.tracker_command:
                policy.tracker_command, ready, reg_t = None, t + 8.0, None
                inits.append(t)
            path.append((ph, pose_to_matrix(act.arm_pos, act.arm_quat)))
            if not preview:
                if not (fail == "stuck" and ph == "descend"):
                    pos, quat = settle(pos, quat, act.arm_pos, act.arm_quat)
                q = q + 0.6 * (act.hand_q - q)
                palm = policy.robot.palm_pose(pos, quat, q)
                point = palm[:3, :3] @ policy.obj_in_palm + palm[:3, 3]
                if ph == "close" and policy.phase == "lift":
                    near = np.linalg.norm(point - policy._centre(cube)) < 0.01   # aimed within 1 cm
                    miss = fail == "always miss" or (fail in ("miss once", "miss, dragged") and misses == 0)
                    misses += miss
                    dragged_at = t
                    held = np.linalg.inv(palm) @ cube if near and not miss else None
                elif ph in ("release", "reopen") and held is not None:
                    held = None
                    cube[2, 3] = box[2, 3]                                  # it falls straight down
                if held is not None:
                    cube = palm @ held
            t += dt
    except (RunFailed, RuntimeError) as e:
        return f"stopped: {e}", path, cube
    return policy.note if policy.finished else f"not finished after {max_s:.0f} s", path, cube


def reach(path):
    """(worst joint margin deg, None) following the commanded flange path with the Panda, or (None, phase) where
    it cannot. Joint limits only: no collisions."""
    from scipy.optimize import least_squares
    arm, q, margin = Panda(), HOME_J, 99.0
    for phase, T in path[::4]:
        def err(x):
            A = arm.fk(x)
            return np.r_[10 * (A[:3, 3] - T[:3, 3]), (A[:3, :3] - T[:3, :3]).ravel(), 2e-3 * (x - q)]
        q = least_squares(err, np.clip(q, J_LO + 1e-3, J_HI - 1e-3), bounds=(J_LO, J_HI), max_nfev=40).x
        A = arm.fk(q)
        if np.linalg.norm(A[:3, 3] - T[:3, 3]) > 0.004 or np.abs(A[:3, :3] - T[:3, :3]).max() > 0.03:
            return None, phase
        margin = min(margin, np.degrees(min((q - J_LO).min(), (J_HI - q).min())))
    return margin, None


def main():
    layouts = [(pose([c[0], c[1], b[2], c[3]]), pose(b), c[2] - b[2]) for c, b in json.loads((DEPLOY / "tools" / "scripted_layouts.json").read_text())]
    ok_all = True

    def check(name, ok, detail):
        nonlocal ok_all
        ok_all &= bool(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}: {detail}")

    # --- the demos' layouts ---
    try:
        import scipy  # noqa: F401
        with_reach = True
    except ImportError:
        with_reach = False
        print("(no scipy: the reach is not checked)")
    results, margins, tilts, drops, times = Counter(), [], Counter(), [], []
    import copy
    for i, (cube, box, bias) in enumerate(layouts):
        conf = copy.deepcopy(CONF)                         # these layouts' own table (an older calibration's frame)
        conf["policy"]["scripted"]["table_z_m"] = float(box[2, 3])
        p = ScriptedPickPolicy(None, conf)
        out, path, end = simulate(p, cube, box, bias=bias)
        if p.cube is not None and p.cube[2, 3] < cube[2, 3] - 1e-6:
            out = "would reach below the real table height"
        if out == "done: cube in the tray" and with_reach:
            m, where = reach(path)
            if m is None:
                out = f"arm cannot reach ({where})"
            else:
                margins.append(m)
        results[out] += 1
        if out == "done: cube in the tray":
            tilts[p.plan["tilt_used"]] += 1
            drops.append(p.plan["cube_drop_mm"])
            times.append(len(path) / CONF["policy"]["hz"])
        if out != "done: cube in the tray":
            print(f"  layout {i}: {out}")
    n = results["done: cube in the tray"]
    print(f"layouts: {n}/{len(layouts)} pick and place" + (f", joint margin at least {min(margins):.0f} deg "
          f"(median {np.median(margins):.0f})" if margins else ""))

    print(f"  the demonstrated tilt used (1 = all): {dict(tilts)}; the cube falls {min(drops)}-{max(drops)} mm into the tray; "
          f"{min(times):.0f}-{max(times):.0f} s with 8 s of detection")

    # --- the required comparison: both items moved 5-10 cm each, orientation kept ---
    rng = np.random.default_rng(0)
    cube, box = layouts[0][0], layouts[0][1]
    p = ScriptedPickPolicy(None, CONF)
    assert simulate(p, cube, box)[0] == "done: cube in the tray"
    conf = copy.deepcopy(CONF)
    conf["policy"]["scripted"].update(method="fixed", waypoints_file=str(Path(tempfile.mkdtemp()) / "w.yaml"))
    Path(conf["policy"]["scripted"]["waypoints_file"]).write_text(json.dumps(p.plan["waypoints"]))
    score, n = Counter(), 0
    f = ScriptedPickPolicy(None, conf)
    _, _, end = simulate(f, cube, box)
    check("fixed waypoints at the nominal layout", f._in_box(f._centre(end), box), f.note)
    while n < 40:
        c, b = cube.copy(), box.copy()
        for T in (c, b):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.10)
            T[:2, 3] += r * np.array([np.cos(a), np.sin(a)])
        n += 1
        for name, pol in (("aria", ScriptedPickPolicy(None, CONF)), ("fixed", ScriptedPickPolicy(None, conf))):
            out, path, end = simulate(pol, c, b)
            in_tray = pol._in_box(pol._centre(end), b) and pol.finished
            if in_tray and with_reach and reach(path)[0] is None:
                in_tray = False
                out = "arm cannot reach"
            score[name] += bool(in_tray)
            if name == "aria" and not in_tray:
                print(f"  moved layout {n}: {out}")
    print(f"moved layouts: aria {score['aria']}/{n}, fixed {score['fixed']}/{n}")
    check("comparison", score["aria"] >= 0.8 * n and score["fixed"] < score["aria"], "aria works on most, fixed on fewer")

    # --- rotations (optional work): both items also turned, cube 0-90 deg (it looks the same every 90),
    # tray -90..90 (every 180) ---
    rot, n, why = Counter(), 0, Counter()
    while n < 60:
        c, b = cube.copy(), box.copy()
        for T, turn in ((c, np.pi / 2), (b, np.pi)):
            a, r = rng.uniform(0, 2 * np.pi), rng.uniform(0.05, 0.10)
            T[:2, 3] += r * np.array([np.cos(a), np.sin(a)])
            yaw = rng.uniform(-turn / 2, turn / 2)
            T[:3, :3] = T[:3, :3] @ np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
        q = np.abs((np.linalg.inv(b) @ np.append(c[:3, 3], 1))[:2])
        if np.all(q < np.abs(f.mesh[f.box_i][:, :2]).max(0) + 0.05):
            continue                                       # cube on or against the tray: not a valid layout
        n += 1
        pol = ScriptedPickPolicy(None, CONF)
        out, path, end = simulate(pol, c, b)
        ok = pol.finished and pol._in_box(pol._centre(end), b)
        if ok and with_reach and reach(path)[0] is None:
            ok, out = False, "arm cannot reach"
        rot[ok] += 1
        if not ok:
            why[out.split("(")[0].strip()] += 1
            print(f"  rotated layout {n}: {out}")
    print(f"rotated layouts: {rot[True]}/{n}" + (f"; not done: {dict(why)}" if why else ""))
    check("rotations", rot[True] >= 0.8 * n, f"{rot[True]}/{n}")

    # --- failures, on the first layout that works ---
    cube, box = next((c, b) for c, b, _ in layouts if simulate(ScriptedPickPolicy(None, CONF), c, b)[0] == "done: cube in the tray")
    run = lambda **kw: simulate(p, cube, box, **kw)   # noqa: E731
    for fail, want in (("miss once", "done: cube in the tray"), ("miss, dragged", "done: cube in the tray"),
                       ("always miss", "stopped: check: the cube stayed on the table"),
                       ("stuck", "stopped: descend: the hand stopped"), ("lost", "stopped: detect: the cube or the tray is not tracked"),
                       ("moving", "stopped: locate: the cube is moving")):
        p = ScriptedPickPolicy(None, CONF)
        out, path, _ = run(fail=fail)
        T = len(path) / CONF["policy"]["hz"]
        check(fail, out.startswith(want) and T <= 90, f"{out} ({T:.0f} s)")
    if CONF["policy"]["scripted"].get("reuse_registration_s"):
        p = ScriptedPickPolicy(None, CONF)
        out, path, _ = run(registered_s=5.0)
        n = sum(ph == "detect" for ph, _ in path) / CONF["policy"]["hz"]
        out2, path2, _ = run(registered_s=5.0)          # the next run: that registration is from before the last
        n2 = sum(ph == "detect" for ph, _ in path2) / CONF["policy"]["hz"]
        check("Track objects, then Start", out.startswith("done") and n < 1.0 and n2 > 5.0,
              f"{out}, detect {n:.1f} s; the next run registers again: detect {n2:.1f} s")
    p = ScriptedPickPolicy(None, CONF)
    out, path, _ = run(preview=True)
    check("preview", out == "done: preview", out)
    conf = json.loads(json.dumps(CONF))
    conf["policy"]["scripted"]["table_z_m"] = float(cube[2, 3])
    p = ScriptedPickPolicy(None, conf)
    out = simulate(p, cube, box, bias=-0.02)[0]
    check("cube tracked 2 cm into a measured table", out == "done: cube in the tray" and abs(p.cube[2, 3] - cube[2, 3]) < 1e-6, out)
    out = simulate(ScriptedPickPolicy(None, conf), cube, box, bias=-0.05)[0]
    check("cube tracked 5 cm into it", out.startswith("stopped: locate"), out)
    far = cube.copy()
    far[:2, 3] = [1.2, 0.0]
    out = simulate(ScriptedPickPolicy(None, CONF), far, box)[0]
    check("cube out of reach", out.startswith("stopped:"), out)
    near = cube.copy()
    near[:2, 3] = box[:2, 3] + box[:2, 0] * 0.19
    out = simulate(ScriptedPickPolicy(None, CONF), near, box)[0]
    print(f"      cube right beside the box: {out}")

    # --- one run in detail ---
    p = ScriptedPickPolicy(None, CONF)
    out, path, _ = run()
    steps = [max(1e3 * np.linalg.norm(b[:3, 3] - a[:3, 3]), 1e-9) for (_, a), (_, b) in zip(path, path[1:])]
    count = Counter(ph for ph, _ in path)
    print(f"one run: {len(path) / CONF['policy']['hz']:.0f} s, largest step {max(steps):.0f} mm per tick, "
          + ", ".join(f"{ph} {count[ph] / CONF['policy']['hz']:.1f}" for ph in PHASES if ph in count))
    check("smooth", max(steps) < 1.3e3 * CONF["policy"]["scripted"]["speed_m_s"] / CONF["policy"]["hz"], f"{max(steps):.0f} mm")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
