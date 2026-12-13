"""The FoundationPose fingertip policies (5 tips in and out, 2026-12-10) in the sim, step by step:

  1. no arm (default): the ORCA hangs from a mocap flange that is exactly where the policy asks (perfect arm
     kinematics), mounted as on origin/control (straight on the flange, palm level at arm.home, wrist -53 deg free);
     the fingers are physical and retargeted with A+B (imitate_common/tips_retarget.py). Shows whether the policy
     itself is good: jitter, fingertips under the table, reaching the cube.
  2. --arm: the Franka too, starting at arm.home's joints, its joint limits narrowed by sim.joint_margin_deg (7 deg,
     --joint-margin-deg): the status line names any joint sitting on that margin (is the safety blocking it?).
  3. tracking delay: the arm command reaches the flange delay ms later and then follows with a first-order lag
     (time constant), in both modes (window sliders, --delay-ms / --lag-ms). The hand is not delayed.

Objects: the training slots exactly (perfect 3D tracking, no camera): the FoundationPose mesh points
(config/meshes/{cube,tray}_points.npy, cube 200 + tray 300) moved with the sim objects, which have the meshes' sizes.
Config: config/sim_fp.yaml on top of station.yaml.

    cd packages/deploy
    pixi run -e sim-policy tips-sim                                   # step 1, fp_final_tips_best
    pixi run -e sim-policy tips-sim --arm                             # step 2
    pixi run -e sim-policy tips-sim --arm --delay-ms 100 --lag-ms 150 # step 3
    pixi run -e sim-policy tips-sim --checkpoint ../policy/policies/dec10_fp/fp_overhead_tips_best.pt
    pixi run -e sim-policy tips-sim --headless --duration 20 --log /tmp/run.npz   # no windows; prints a summary

Window: the map (drag the cube / tray, mouse wheel turns them; the dot = the fingertips now), Reset (objects where
the map has them, the hand/arm at home), Run / Pause, sliders (delay, lag, replan every N ticks, lookahead, chunk
fade-in, speed) and the status. Viewer: target fingertips (green), the newest predicted chunk (white, mean of the
tips), the fingertips' trail (yellow), the object slots (cube yellow, tray cyan; off with --no-points).
"""
import argparse
import json
import signal
import subprocess
import os
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1] / "deploy"
TICK = 0.1
SUB = 0.01                  # physics is stepped in 10 ms pieces: the delayed / lagged arm target is updated in between
TRAIL = 300
SETTINGS = ("delay_ms", "lag_ms", "replan", "lookahead_ms", "ramp_ms", "speed")
STATUS = ("t", "running", "plans", "tips_cube_cm", "cube_lift_cm", "cube_in_tray", "jerk_mm", "step_mm", "below_mm",
          "below_ticks", "plan_min_z_mm", "tip_err_mm", "track_err_mm", "margin_joints", "tips_x", "tips_y",
          "phys_min_z_mm", "reflex")
# the start layout vs the training demos' starts (DemoStarts.match): nearest demo overall and its distances, how many
# demos are within tolerance per part and on all parts, the hand's wrist on the map
LAYOUT_FIELDS = ("demo_ep", "cube_cm", "tray_cm", "tray_yaw_deg", "wrist_cm", "worst_ratio", "n_cube", "n_tray",
                 "n_wrist", "n_all", "wrist_x", "wrist_y", "valid")


def main():
    if sys.argv[1:2] == ["--window"]:          # the window process (start_window)
        return window_main(*sys.argv[2:4])
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arm", action="store_true", help="step 2: the Franka arm instead of a floating flange")
    ap.add_argument("--checkpoint", help="checkpoint path (relative to packages/deploy) or a short name")
    ap.add_argument("--joint-margin-deg", type=float, help="--arm: narrow the joint limits by this (default: config)")
    ap.add_argument("--delay-ms", type=float, default=0.0, help="arm command dead time")
    ap.add_argument("--lag-ms", type=float, default=0.0, help="arm first-order lag time constant")
    ap.add_argument("--replan", type=int, help="predict every N ticks (default: config policy.chunk.replan_every)")
    ap.add_argument("--objects", nargs=6, type=float, metavar=("CX", "CY", "CYAW", "TX", "TY", "TYAW"),
                    help="cube and tray start (m, deg; default: config sim.objects)")
    ap.add_argument("--start", nargs=6, type=float, metavar=("X", "Y", "Z", "ROLL", "PITCH", "YAW"),
                    help="hand start: palm position (m) and rotation from its home orientation (deg, base x/y/z)")
    ap.add_argument("--start-shift", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"),
                    help="hand start: the home palm moved by this (m, same orientation)")
    ap.add_argument("--replay-demo", type=int, metavar="EP",
                    help="no model: play demo EP's recorded hand back as the policy output (sim.demo_starts must be "
                         "exported with --trajectories); also starts as that demo did unless --start / --start-demo")
    ap.add_argument("--replay-hands", choices=("all8", "tips", "palm"), default="all8",
                    help="--replay-demo: all8 = palm from wrist + knuckles, fingers to the recorded tips; tips = palm "
                         "fitted to the tips; palm = fingers closing on the recorded grasp flag")
    ap.add_argument("--replay-shift", nargs=3, type=float, default=[0.0, 0.0, 0.0], metavar=("DX", "DY", "DZ"),
                    help="--replay-demo: move the whole recorded hand (and its start) by this (m, base frame)")
    ap.add_argument("--replay-grasp-shift", type=int, default=0, metavar="N",
                    help="--replay-demo: the fingers (tips in the palm frame) as N frames later in the demo (N > 0: "
                         "they close earlier), the palm unchanged")
    ap.add_argument("--start-demo", type=int, metavar="EP",
                    help="start as demo episode EP did: its hand, and its cube and tray unless --objects")
    ap.add_argument("--run", action="store_true", help="start running at once")
    ap.add_argument("--no-points", action="store_true", help="don't draw the object slots")
    ap.add_argument("--headless", action="store_true", help="no viewer or window: run --duration s and print a summary")
    ap.add_argument("--duration", type=float, default=20.0)
    ap.add_argument("--frames", help="--headless: save --n-frames images over the run here (f<k>_t<s>.jpg, the "
                                     "overview and the side camera side by side)")
    ap.add_argument("--n-frames", type=int, default=8)
    ap.add_argument("--frames-until", type=float, help="the last image's time (s; default: the end of the run)")
    ap.add_argument("--frame-times", type=float, nargs="+", help="--frames at these times (s) instead of evenly")
    ap.add_argument("--frames-side", action="store_true", help="--frames: add a side view at the cube's height")
    ap.add_argument("--frames-targets", action="store_true",
                    help="--frames: draw the target keypoints (where the replayed hand should be) as green dots")
    ap.add_argument("--log", help="save every tick (targets, tips, flange, metrics) to this .npz at the end")
    a = ap.parse_args()

    os.chdir(DEPLOY)
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    os.environ.setdefault("IMITATE_DEPLOY_OVERRIDES", "config/sim_fp.yaml")
    if a.checkpoint:
        os.environ["IMITATE_POLICY_CHECKPOINT"] = a.checkpoint
    import mujoco

    from deploy import config as cfg
    from deploy.policies.tips_track import ReplayPolicy, TipsTrackPolicy
    from imitate_common import contract, hand
    from imitate_common.retarget import REST_RAD
    from imitate_common.hand_points import palm_alignment, palm_from_keypoints
    from imitate_common.tips_retarget import keypoints_human
    from imitate_common.transforms import matrix_to_quat
    from imitate_common.urdf import rpy_matrix
    from sim.robot import arm_ik, arm_ik_comfortable
    from sim.model import DEFAULTS
    from sim.robot import SimStation

    conf = cfg.load()
    sc = conf["sim"]
    home = np.asarray(conf["arm"]["home"], float)
    q_home = np.deg2rad(conf["arm"]["home_joints_deg"])
    objects = [dict(d, **o) for d, o in zip(DEFAULTS["objects"], sc["objects"])]
    if a.objects:
        for k in range(2):
            objects[k] = dict(objects[k], xy=a.objects[3 * k:3 * k + 2], yaw=a.objects[3 * k + 2])
    # the whole sim section (sim_s2r.yaml's hand servos, delay, stops, sticky_grasp reach the model), objects as above
    st = SimStation(conf, sim_conf=dict(sc, objects=objects, floating=not a.arm, table=sc.get("table") or {}),
                    start_flange=home[:3], start_quat=home[3:])
    m, d = st.m, st.d
    z_table = float(st.info["z_table"])
    # perfect tracking: the training slots = the mesh points (mesh origin: bottom centre; body origin: box centre)
    st.obj_local = [np.load(cfg.resolve(p)).astype(np.float64) - [0.0, 0.0, o["half"][2]]
                    for p, o in zip(sc["meshes"]["points"], objects)]
    st.obj_id = np.concatenate([np.full(len(P), k) for k, P in enumerate(st.obj_local)])
    arm_jnt = [m.joint(n).id for n in contract.ARM_JOINT_NAMES] if a.arm else []
    margin = np.deg2rad(sc.get("joint_margin_deg", 7.0) if a.joint_margin_deg is None else a.joint_margin_deg)
    for j in arm_jnt:
        m.jnt_limited[j] = 1
        m.jnt_range[j] = m.jnt_range[j] + [margin, -margin]
    if a.arm and np.any(np.abs(q_home - m.jnt_range[arm_jnt].mean(1)) > np.diff(m.jnt_range[arm_jnt], axis=1)[:, 0] / 2):
        sys.exit("arm.home_joints_deg is outside the narrowed joint limits")

    if a.replay_demo is not None:
        if not sc.get("demo_starts"):
            sys.exit("--replay-demo needs sim.demo_starts (a file from export_demo_starts.py --trajectories)")
        e = next((x for x in json.loads(cfg.resolve(sc["demo_starts"]).read_text())["episodes"]
                  if x["episode"] == a.replay_demo), None)
        if e is None or "frames" not in e:
            sys.exit(f"demo {a.replay_demo} not in {sc['demo_starts']}, or exported without --trajectories")
        frames, last = [], None
        for f in e["frames"]:                                   # untracked frames: hold the last tracked one
            last = f if f is not None else last
            frames.append(last if last is not None else next(x for x in e["frames"] if x is not None))
        frames = replay_correction(frames, a.replay_shift, a.replay_grasp_shift)
        conf["policy"]["replay"] = {"frames": frames, "grasp": e.get("grasp"), "hands": a.replay_hands}
        pol = ReplayPolicy(None, conf)
        cp = np.array([c for c in e["cube_path"] if c is not None])
        a.demo_outcome = (f"the human in demo {a.replay_demo} ({len(frames) / 10:.1f} s): cube lifted up to "
                          f"{(cp[:, 2].max() - cp[0, 2]) * 100:.1f} cm, moved {np.linalg.norm(cp[-1, :2] - cp[0, :2]) * 100:.1f} cm")
        print(f"replaying demo {a.replay_demo}: {len(frames)} frames, hands {a.replay_hands} (no model)", flush=True)
        if a.start_demo is None and not a.start:
            a.start_demo = a.replay_demo
    else:
        print(f"loading {conf['policy']['checkpoint']} ...", flush=True)
        pol = TipsTrackPolicy(cfg.resolve(conf["policy"]["checkpoint"]), conf)
    pol.table_z = z_table
    if a.replan:
        pol.set_chunk(replan_every=a.replan)
    q_start = REST_RAD.copy()
    q_start[0] = np.deg2rad(conf["policy"]["retarget"].get("wrist_deg", -53.0))
    tray_top = z_table + 2 * objects[1]["half"][2]
    demos = DemoStarts(cfg.resolve(sc["demo_starts"]), sc["layout_tol"]) if sc.get("demo_starts") else None

    def place_objects(objs):
        for b, (x, y, yaw) in zip(st.obj_bodies, objs):
            j = m.body_jntadr[b]
            qa = m.jnt_qposadr[j]
            d.qpos[qa:qa + 3] = x, y, m.qpos0[qa + 2]
            d.qpos[qa + 3:qa + 7] = np.cos(np.deg2rad(yaw) / 2), 0.0, 0.0, np.sin(np.deg2rad(yaw) / 2)
            d.qvel[m.jnt_dofadr[j]:m.jnt_dofadr[j] + 6] = 0.0
        mujoco.mj_forward(m, d)

    # the hand's start: the palm at (x, y, z) m, turned by roll / pitch / yaw (deg, about the base's x / y / z) from
    # its orientation at arm.home; the wrist as the free-wrist rule gives, the flange through the mount
    T_home_palm = pol.retarget.palm_pose(home[:3], home[3:], q_start[0])
    home_start = [*T_home_palm[:3, 3], 0.0, 0.0, 0.0]

    def start_flange(v):
        """Start vector -> (flange pos, flange quat, hand q, arm q or None, ok): ok 1, 0 = the arm cannot reach it,
        -1 = a fingertip or the palm would start in the table."""
        T = np.eye(4)
        T[:3, :3] = rpy_matrix(*np.deg2rad(v[3:6])) @ T_home_palm[:3, :3]
        T[:3, 3] = v[:3]
        w = pol.retarget.wrist_for(T[:3, :3])
        Tf = T @ np.linalg.inv(pol.retarget.flange_to_palm(w))
        q = q_start.copy()
        q[0] = w
        pos, quat = Tf[:3, 3], matrix_to_quat(Tf[:3, :3])
        if min(pol.retarget.tips_human(T, q)[:, 2].min(), T[2, 3]) < z_table + 0.01:
            return pos, quat, q, None, -1
        if not a.arm:
            return pos, quat, q, None, 1
        if np.allclose(v, home_start):
            return pos, quat, q, q_home, 1
        lo, hi = m.jnt_range[arm_jnt].T
        q_arm, err = arm_ik(pos, quat, q_start=q_home, seeds=8)
        if not (err < 2e-3 and np.all((q_arm > lo) & (q_arm < hi))):
            # the solution near home breaks the narrowed limits: of solutions from random starts, the one furthest
            # from the limits (the arm may still reach it in another posture)
            q_arm, err, mrg = arm_ik_comfortable(pos, quat, seeds=20)
            if q_arm is None or mrg <= margin:
                return pos, quat, q, None, 0
        return pos, quat, q, q_arm, int(err < 2e-3 and np.all((q_arm > lo) & (q_arm < hi)))

    def start_from_demo(e):
        """The start vector putting the palm where demo e's hand started (wrist + knuckles give its frame)."""
        kp = np.zeros((8, 3))
        kp[5], kp[6:8] = e["wrist"], e["knuckles"]
        T = palm_from_keypoints(kp, palm_alignment(pol.retarget.model))
        R = T[:3, :3] @ T_home_palm[:3, :3].T
        rpy = [np.arctan2(R[2, 1], R[2, 2]), np.arcsin(np.clip(-R[2, 0], -1, 1)), np.arctan2(R[1, 0], R[0, 0])]
        return [*T[:3, 3], *np.degrees(rpy)]

    def reset(objs, v, toward_from=None):
        """Objects at objs, the hand at start v; False (nothing changed) when the arm cannot reach it or it is in the
        table. toward_from (a reachable start): then instead the furthest start on the way from it to v that works
        (sh["start"] becomes that one, sh["hand"][0] = 2: partly)."""
        pos, quat, q, q_arm, ok = start_flange(v)
        if ok != 1 and toward_from is not None:
            # bisection on the way from the reachable start to v (5 steps: within 3 % of the furthest one that works)
            why = "in the table" if ok < 0 else "out of the arm's reach"
            print(f"hand start {np.round(v, 3).tolist()} is {why}: looking for the closest one that works ...",
                  flush=True)
            a0, a1 = np.asarray(toward_from, float), np.asarray(v, float)
            lo_f, hi_f, best = 0.0, 1.0, start_flange(list(a0))
            for _ in range(5):
                mid = (lo_f + hi_f) / 2
                r = start_flange(list(a0 + mid * (a1 - a0)))
                if r[4] == 1:
                    lo_f, best = mid, r
                else:
                    hi_f = mid
            pos, quat, q, q_arm, ok = best
            if ok == 1:
                sh["start"][:] = a0 + lo_f * (a1 - a0)
                sh["hand"][:] = [2.0, np.degrees(q[0])]
                print(f"  using the start {lo_f * 100:.0f} % of the way there: {np.round(sh['start'], 3).tolist()}",
                      flush=True)
        else:
            sh["hand"][:] = [float(ok), np.degrees(q[0])]
        if ok != 1:
            sh["hand"][:] = [float(ok), np.degrees(q[0])]
            return False
        st.reset(pos, quat, hand_q=q, q_arm=q_arm)
        place_objects(objs)
        pol.reset(None)
        return True

    objs0 = [[float(o["xy"][0]), float(o["xy"][1]), float(o.get("yaw", 0))] for o in objects]
    # state shared with the window: one float64 block (shared memory when there is a window)
    shm = gui = None
    if a.headless:
        buf = bytearray(8 * SHARED_SIZE)
    else:
        from multiprocessing import shared_memory
        shm = shared_memory.SharedMemory(create=True, size=8 * SHARED_SIZE)
        OWNED_SHM.append(shm)                    # unlinked at exit whatever happens (see __main__)
        buf = shm.buf
    sh = shared(buf)
    sh["objs"][:] = sum(objs0, [])
    sh["cmd"][:] = [1, 1] if a.run or a.headless else [0, 0]
    sh["set"][:] = [a.delay_ms, a.lag_ms, pol.replan_every, pol.lookahead * 1e3, pol.ensembler.ramp_s * 1e3, 1.0]

    def layout():
        """The scene now vs the demos' starts -> sh["layout"]."""
        if demos is None:
            return
        (cp, _), (tp, tq) = st.object_poses()
        pos, quat = st.flange_pose()
        q = st.hand_q()
        wrist = keypoints_human(pol.retarget.palm_pose(pos, quat, q[0]), q, pol.retarget.scaler, pol.retarget.model)[5]
        sh["layout"][:] = demos.match(cp[:2], tp[:2], np.degrees(2 * np.arctan2(tq[3], tq[0])), wrist)

    start0 = list(a.start) if a.start else [*(np.array(home_start[:3]) + a.start_shift), 0.0, 0.0, 0.0]
    if a.start_demo is not None:
        if demos is None:
            sys.exit("--start-demo needs sim.demo_starts")
        e = next(e for e in demos.eps if e["episode"] == a.start_demo)
        start0 = start_from_demo(e)
        if a.replay_demo is not None:             # the replay's correction moves its start too
            start0[:3] = list(np.add(start0[:3], a.replay_shift))
        if not a.objects:                        # the demo's whole start: its cube and tray too
            objs0 = [[*e["cube"]["xy"], e["cube"]["yaw"]], [*e["tray"]["xy"], e["tray"]["yaw"]]]
            sh["objs"][:] = sum(objs0, [])
    sh["start"][:] = start0
    if not reset(objs0, start0, toward_from=home_start):
        sys.exit("not even arm.home works as the hand start (outside the narrowed joint limits?)")
    good_start = list(sh["start"][:])
    layout()
    if not a.headless:
        gui = start_window(shm.name, {
            "table": {"size": list(st.info["sim_conf"]["table"]["size"]),
                      "center": list(st.info["sim_conf"]["table"]["center"])},
            "halves": [list(o["half"][:2]) for o in objects],
            "mode": f"Franka arm · joint margin {np.degrees(margin):.0f}°" if a.arm else "no arm · perfect flange",
            "checkpoint": Path(conf["policy"]["checkpoint"]).name, "parent": os.getpid(),
            "demos": [] if demos is None else [{"ep": e["episode"], "cube": e["cube"]["xy"], "tray": e["tray"]["xy"],
                                                 "yaw": e["tray"]["yaw"], "wrist": e["wrist"][:2]} for e in demos.eps],
            "tol": None if demos is None else demos.tol.tolist(), "home_start": home_start})

    z0 = m.qpos0[m.jnt_qposadr[m.body_jntadr[st.obj_bodies[0]]] + 2]
    log = {k: [] for k in ("t", "target", "tips", "flange_cmd", "flange", "chunk_min_z", "cube", "in_tray",
                           "margin", "arm_q", "contacts", "chunk_end", "chunk_1s", *pol_info_keys())}
    stats = {"below_ticks": 0, "plans": 0}
    trail, running, t_run, seq, last_objs = [], False, 0.0, 0, objs0
    last_start, start_dirty = list(start0), None
    queue, arm_f, target = deque(), None, None

    def arm_update(now):
        """The delayed, lagged arm target at sim time now -> the arm (mocap or impedance controller)."""
        nonlocal arm_f
        s = list(sh["set"][:])
        cmd = None
        while queue and queue[0][0] <= now + 1e-9:
            cmd = queue.popleft()[1:]
        if cmd is not None:
            arm_update.latest = cmd
        latest = getattr(arm_update, "latest", None)
        if latest is None:
            return
        if arm_f is None or s[1] <= 0:
            arm_f = [np.array(latest[0]), np.array(latest[1])]
        else:
            al = 1.0 - np.exp(-SUB / (s[1] * 1e-3))
            qn = np.array(latest[1]) * (1 if np.dot(latest[1], arm_f[1]) >= 0 else -1)
            arm_f = [arm_f[0] + al * (latest[0] - arm_f[0]), arm_f[1] + al * (qn - arm_f[1])]
            arm_f[1] /= np.linalg.norm(arm_f[1])
        st.command_arm(arm_f[0], arm_f[1])

    def tick():
        nonlocal target, t_run
        obs = st.observation()
        act = pol.act(obs)
        target = act.keypoints
        info = act.info
        stats["plans"] += int(info["replanned"])
        stats["below_ticks"] += int(info["below_table_mm"] > 0)
        delay = sh["set"][0] * 1e-3
        queue.append((st.t + delay, act.arm_pos, act.arm_quat))
        st.command_hand(act.hand_q)
        for _ in range(int(round(TICK / SUB))):
            arm_update(st.t)
            st.step(SUB)
        t_run += TICK
        pos, quat = st.flange_pose()
        tips = pol.retarget.tips_human(pol.retarget.palm_pose(pos, quat, st.hand_q()[0]), st.hand_q())
        for k, v in (("t", t_run), ("target", target), ("tips", tips), ("flange_cmd", np.r_[act.arm_pos, act.arm_quat]),
                     ("flange", np.r_[pos, quat]), ("chunk_min_z", pol.chunk[..., 2].min()),
                     ("chunk_end", pol.chunk[-1].mean(0)), ("chunk_1s", pol.chunk[min(9, len(pol.chunk) - 1)].mean(0))):
            log[k].append(v)
        for k in pol_info_keys():
            log[k].append(info[k])
        return info, tips, pos, act

    def status(info, tips, pos, act):
        cube = st.object_poses()[0][0]
        tray_p, tray_q = st.object_poses()[1]
        yaw = 2 * np.arctan2(tray_q[3], tray_q[0])
        rel = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]) @ (cube[:2] - tray_p[:2])
        in_tray = bool(np.all(np.abs(rel) < np.asarray(objects[1]["half"][:2])) and cube[2] < tray_top + 0.02)
        on_margin = 0
        if a.arm:
            q = st.arm_q()
            lo, hi = m.jnt_range[arm_jnt].T
            for i, near in enumerate((q - lo < np.deg2rad(1.0)) | (hi - q < np.deg2rad(1.0))):
                on_margin |= int(near) << i
        phys = st.keypoints()[:5, 2].min()
        vals = [t_run, float(running), stats["plans"], np.linalg.norm(tips.mean(0) - cube) * 100, (cube[2] - z0) * 100,
                float(in_tray), info["jerk_mm"], info["step_mm"], info["below_table_mm"], stats["below_ticks"],
                info["plan_min_z_mm"], info["tip_err_mm"], np.linalg.norm(act.arm_pos - pos) * 1e3, on_margin,
                tips.mean(0)[0], tips.mean(0)[1], (phys - z_table) * 1e3, float(bool(st.reflex))]
        sh["status"][:] = vals
        log["cube"].append(cube)
        log["in_tray"].append(in_tray)
        log["margin"].append(on_margin)
        log["arm_q"].append(st.arm_q() if a.arm else np.zeros(7))
        log["contacts"].append(";".join(sorted({f"{x}/{y}" for x, y in st.active_contacts(["cube", "tray"])})))
        return dict(zip(STATUS, vals))

    def report(s):
        names = [f"j{i + 1}" for i in range(7) if int(s["margin_joints"]) >> i & 1]
        print(f"t={s['t']:5.1f}s plans {s['plans']:3.0f} | tips->cube {s['tips_cube_cm']:5.1f} cm, cube lift "
              f"{s['cube_lift_cm']:4.1f} cm{' IN TRAY' if s['cube_in_tray'] else ''} | jerk {s['jerk_mm']:4.1f} mm, "
              f"step {s['step_mm']:4.1f} mm | target under table {s['below_mm']:4.1f} mm ({s['below_ticks']:.0f} ticks), "
              f"plan min z {s['plan_min_z_mm']:5.1f} mm | ik {s['tip_err_mm']:4.1f} mm | arm lag "
              f"{s['track_err_mm']:5.1f} mm" + (f" | ON JOINT MARGIN: {' '.join(names)}" if names else ""), flush=True)

    if a.headless:
        if demos is not None:
            L = dict(zip(LAYOUT_FIELDS, sh["layout"]))
            print(f"start layout: nearest demo ep {L['demo_ep']:.0f} (cube {L['cube_cm']:.1f} cm, tray {L['tray_cm']:.1f} cm "
                  f"/ {L['tray_yaw_deg']:.0f} deg, wrist {L['wrist_cm']:.1f} cm; worst {L['worst_ratio']:.1f}x tolerance); "
                  f"demos within tolerance: cube {L['n_cube']:.0f}, tray {L['n_tray']:.0f}, wrist {L['n_wrist']:.0f}, "
                  f"all three {L['n_all']:.0f} of {len(demos.eps)}", flush=True)
        t_end = time.perf_counter()
        info = None
        shots = (FrameShots(m, a.frames, a.n_frames, a.frames_until or a.duration - 0.3,
                            d.xpos[st.obj_bodies[0]].copy(), times=a.frame_times, side=a.frames_side,
                            targets=a.frames_targets) if a.frames else None)
        while t_run < a.duration - 1e-9:
            info, tips, pos, act = tick()
            s = status(info, tips, pos, act)
            if shots is not None:
                shots.maybe(d, t_run, target)
            if round(t_run, 1) % 1.0 < 1e-6:
                report(s)
        summary(log, a, time.perf_counter() - t_end)
        return 0

    import mujoco.viewer
    viewer = mujoco.viewer.launch_passive(m, d)
    stop = []                                    # Ctrl-C: leave the loop and clean up (not an exception mid-step)
    signal.signal(signal.SIGINT, lambda *_: stop.append(1))
    next_tick = next_layout = time.perf_counter()
    try:
        while viewer.is_running() and not stop:
            objs = [list(sh["objs"][3 * k:3 * k + 3]) for k in range(2)]
            if objs != last_objs and not running and t_run == 0.0:
                with viewer.lock():
                    place_objects(objs)
                last_objs = objs
            v = list(sh["start"][:])
            if v != last_start and not running and t_run == 0.0:      # the hand start was edited: place it once
                last_start, start_dirty = v, time.perf_counter()     # the edit settles (IK with the arm)
            if start_dirty is not None and time.perf_counter() - start_dirty > 0.15:
                start_dirty = None
                with viewer.lock():
                    if reset(objs, v):
                        good_start = v
            if sh["cmd"][1] != seq:
                seq, code = sh["cmd"][1], sh["cmd"][0]
                if code == 1:                                      # run / resume
                    if t_run == 0.0:
                        s = list(sh["set"][:])
                        pol.set_chunk(replan_every=s[2], lookahead_s=s[3] * 1e-3, ramp_s=s[4] * 1e-3)
                        print(f"run: delay {s[0]:.0f} ms, lag {s[1]:.0f} ms, replan every {pol.replan_every}, lookahead "
                              f"{pol.lookahead * 1e3:.0f} ms, fade-in {pol.ensembler.ramp_s * 1e3:.0f} ms", flush=True)
                    running = True
                elif code == 2:
                    running = False
                elif code == 3:                                    # reset
                    running, t_run, trail, target = False, 0.0, [], None
                    queue.clear()
                    arm_f = None
                    arm_update.latest = None
                    stats.update(below_ticks=0, plans=0)
                    sh["status"][0] = 0.0
                    with viewer.lock():
                        if not reset(objs, list(sh["start"][:])):
                            reset(objs, good_start)
                    last_objs = objs
                elif code in (4, 5) and t_run == 0.0:              # hand start: nearest demo's / home
                    e = None
                    if code == 4 and demos is not None:
                        ep = int(sh["layout"][LAYOUT_FIELDS.index("demo_ep")])
                        e = next(x for x in demos.eps if x["episode"] == ep)
                    v = start_from_demo(e) if e is not None else home_start
                    with viewer.lock():
                        if reset(objs, v, toward_from=good_start):
                            good_start = list(sh["start"][:])
                    sh["start"][:] = good_start
                    last_start = list(good_start)
            now = time.perf_counter()
            if running and now >= next_tick:
                with viewer.lock():
                    info, tips, pos, act = tick()
                s = status(info, tips, pos, act)
                trail = (trail + [tips.mean(0)])[-TRAIL:]
                if round(t_run, 1) % 1.0 < 1e-6:
                    report(s)
                next_tick = now + TICK / max(sh["set"][5], 0.05)
            elif not running:
                next_tick = now
                sh["status"][1] = 0.0
                if t_run == 0.0 and now >= next_layout:               # the start layout, live while it is edited
                    layout()
                    next_layout = now + 0.2
            with viewer.lock():
                draw(viewer.user_scn, target, trail, pol.chunk if t_run > 0 else None,
                     None if a.no_points else st.object_points(), st.obj_id, mujoco)
            viewer.sync()
            time.sleep(0.01)
    finally:
        viewer.close()
        if gui is not None:
            gui.terminate()
        release_shm()
        if t_run > 0:
            summary(log, a, None)
    return 0


OWNED_SHM = []          # the shared-memory block this process created


class FrameShots:
    """Images of a headless run, n evenly over [0.3 s, until] or at the given times: the overview camera and a
    close-up of the cube's start position (a free camera looking at focus) side by side; side=True adds a view from
    the side at the cube's height, targets=True draws the replay's target keypoints (where the recorded hand is) as
    green dots."""

    def __init__(self, m, out_dir, n, until, focus, size=(360, 480), times=None, side=False, targets=False):
        import mujoco

        self.out = Path(out_dir)
        self.out.mkdir(parents=True, exist_ok=True)
        self.r = mujoco.Renderer(m, *size)
        self.views = ["overview"]
        for dist, az, el in [(0.55, -135.0, -25.0)] + ([(0.5, 180.0, -3.0)] if side else []):
            c = mujoco.MjvCamera()
            c.lookat[:] = focus
            c.distance, c.azimuth, c.elevation = dist, az, el
            self.views.append(c)
        self.times = sorted(times) if times else list(np.round(np.linspace(0.3, until, n), 1))
        self.targets, self.k = targets, 0

    def maybe(self, d, t, target=None):
        if self.k >= len(self.times) or t < self.times[self.k] - 1e-6:
            return
        from PIL import Image
        from sim.runner import add_markers

        imgs = []
        for cam in self.views:
            self.r.update_scene(d, camera=cam)
            if self.targets and target is not None:
                add_markers(self.r.scene, [(p, 0.007, (0.1, 0.9, 0.2, 0.9)) for p in np.asarray(target)])
            imgs.append(self.r.render())
        Image.fromarray(np.concatenate(imgs, axis=1)).save(self.out / f"f{self.k}_t{t:.1f}.jpg", quality=85)
        self.k += 1


def replay_correction(frames, shift, grasp_shift):
    """A demo's frames (24 numbers: 5 tips, wrist, index/pinky knuckle) with the data-correction edits: the whole hand
    moved by shift (m), and the tips at frame t taken from frame t + grasp_shift in the palm frame (wrist + knuckles),
    so the fingers open and close earlier / later while the palm keeps its path."""
    from imitate_common.transforms import wrist_frame

    kp = np.asarray(frames, dtype=np.float64).reshape(len(frames), 8, 3)
    if grasp_shift:
        T = np.array([wrist_frame(k[5], k[6], k[7]) for k in kp])
        local = np.einsum("tji,tkj->tki", T[:, :3, :3], kp[:, :5] - T[:, None, :3, 3])   # tips in each frame's palm
        src = np.clip(np.arange(len(kp)) + grasp_shift, 0, len(kp) - 1)
        kp[:, :5] = np.einsum("tij,tkj->tki", T[:, :3, :3], local[src]) + T[:, None, :3, 3]
    kp += np.asarray(shift, dtype=np.float64)
    return kp.reshape(len(kp), 24).tolist()


def release_shm():
    """Unlink the window's shared memory (idempotent)."""
    while OWNED_SHM:
        shm = OWNED_SHM.pop()
        try:
            shm.close()
        except BufferError:               # numpy views still alive: the process ends anyway
            pass
        try:
            shm.unlink()
        except FileNotFoundError:
            pass


LAYOUT = (("objs", 6), ("cmd", 2), ("set", len(SETTINGS)), ("status", len(STATUS)), ("layout", len(LAYOUT_FIELDS)),
          ("start", 6), ("hand", 2))       # start: the hand start (x, y, z m, roll, pitch, yaw deg); hand: reachable, wrist deg
SHARED_SIZE = sum(n for _, n in LAYOUT)
# the window runs under the system Python when it has Tk: pixi's Tk has no Xft (bitmap fonts only)
GUI_PYTHONS = ("/usr/bin/python3", sys.executable)


class DemoStarts:
    """The training demos' starts (export_demo_starts.py) and how close a layout is to them. Per part: cube xy, tray
    xy, tray yaw modulo 180 (symmetric), the human wrist keypoint (3D). tol: those parts' tolerances (cm, deg); a part
    is "in" when within tol of a demo; the nearest demo minimises the sum of (distance / tol)^2."""

    def __init__(self, path, tol):
        self.eps = json.loads(Path(path).read_text())["episodes"]
        self.tol = np.array([tol["cube_cm"], tol["tray_cm"], tol["tray_yaw_deg"], tol["wrist_cm"]], float)
        self.cube = np.array([e["cube"]["xy"] for e in self.eps])
        self.tray = np.array([e["tray"]["xy"] for e in self.eps])
        self.yaw = np.array([e["tray"]["yaw"] for e in self.eps]) % 180
        self.wrist = np.array([e["wrist"] for e in self.eps])

    def match(self, cube_xy, tray_xy, tray_yaw, wrist):
        """-> LAYOUT_FIELDS values."""
        dyaw = np.abs((self.yaw - tray_yaw % 180 + 90) % 180 - 90)
        D = np.stack([np.linalg.norm(self.cube - cube_xy, axis=1) * 100, np.linalg.norm(self.tray - tray_xy, axis=1) * 100,
                      dyaw, np.linalg.norm(self.wrist - wrist, axis=1) * 100], axis=1)
        R = D / self.tol
        i = int(np.argmin((R ** 2).sum(1)))
        within = R <= 1.0
        tray_in = within[:, 1] & within[:, 2]
        return [self.eps[i]["episode"], *D[i], R[i].max(), within[:, 0].sum(), tray_in.sum(), within[:, 3].sum(),
                (within[:, 0] & tray_in & within[:, 3]).sum(), wrist[0], wrist[1], 1.0]


def shared(buf):
    """{name: float64 view} over one buffer, LAYOUT order."""
    arr, out, i = np.ndarray(SHARED_SIZE, np.float64, buffer=buf), {}, 0
    for k, n in LAYOUT:
        out[k] = arr[i:i + n]
        i += n
    return out


def start_window(shm_name, info):
    """The window in its own process (Tk next to the MuJoCo viewer segfaults X11), under the first of GUI_PYTHONS
    that has tkinter and numpy; -I keeps the pixi env's packages (and its Tk) out of it."""
    for py in GUI_PYTHONS:
        if Path(py).exists() and subprocess.run([py, "-I", "-c", "import tkinter, numpy"],
                                                capture_output=True).returncode == 0:
            # own session: the terminal's Ctrl-C goes to the sim only, which then closes the window
            return subprocess.Popen([py, "-I", str(Path(__file__).resolve()), "--window", shm_name, json.dumps(info)],
                                    start_new_session=True)
    print("no Python with tkinter for the window: viewer only", flush=True)
    return None


def window_main(shm_name, info):
    from multiprocessing import resource_tracker, shared_memory
    shm = shared_memory.SharedMemory(name=shm_name)
    resource_tracker.unregister(shm._name, "shared_memory")   # the sim owns (and unlinks) it
    window(shared(shm.buf), json.loads(info))


def pol_info_keys():
    return ("tip_err_mm", "below_table_mm", "step_mm", "jerk_mm", "plan_min_z_mm", "replanned", "wrist_deg",
            "palm_fit_step_deg", "palm_step_clamped", "palm_tilt_clamped", "grasp_p")


def summary(log, a, wall):
    """The run's numbers (what tells a jittery or table-diving policy), and the log file."""
    if getattr(a, "demo_outcome", None):
        print(a.demo_outcome, flush=True)
    if not log["t"]:
        return
    jerk, below = np.array(log["jerk_mm"]), np.array(log["below_table_mm"])
    lag = np.linalg.norm(np.array(log["flange_cmd"])[:, :3] - np.array(log["flange"])[:, :3], axis=1) * 1e3
    print(f"\nsummary over {log['t'][-1]:.1f} s{f' ({wall:.1f} s wall)' if wall else ''}: jerk p50/p95/max "
          f"{np.percentile(jerk, 50):.1f}/{np.percentile(jerk, 95):.1f}/{jerk.max():.1f} mm, target under the table in "
          f"{(below > 0).mean() * 100:.0f} % of ticks (max {below.max():.1f} mm), chunk min z "
          f"{np.min(log['plan_min_z_mm']):.1f} mm, IK p95 {np.percentile(log['tip_err_mm'], 95):.1f} mm, arm lag p50/max "
          f"{np.median(lag):.1f}/{lag.max():.1f} mm", flush=True)
    if log["cube"]:
        cube = np.array(log["cube"])
        n = min(len(cube), len(log["tips"]))
        reach = np.linalg.norm(np.array(log["tips"])[:n].mean(1) - cube[:n], axis=1)
        print(f"task: closest fingertips -> cube {reach.min() * 100:.1f} cm, cube lifted up to "
              f"{(cube[:, 2] - cube[0, 2]).max() * 100:.1f} cm, in the tray at the end: {bool(log['in_tray'][-1])}",
              flush=True)
    if a.log:
        np.savez(a.log, **{k: np.asarray(v) for k, v in log.items()})
        print(f"saved {a.log}", flush=True)


def draw(scn, target, trail, chunk, pts, obj_id, mujoco):
    scn.ngeom = 0

    def add(size, pos, rgba):
        if scn.ngeom < scn.maxgeom:
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_SPHERE, [size, 0, 0],
                                np.asarray(pos, float), np.eye(3).reshape(9), np.asarray(rgba, np.float32))
            scn.ngeom += 1

    if target is not None:
        for p in target:
            add(0.008, p, (0.1, 0.9, 0.2, 1))
    for p in trail[::2]:
        add(0.003, p, (1.0, 0.85, 0.1, 0.8))
    if chunk is not None:
        for step in chunk:
            add(0.004, step.mean(0), (1, 1, 1, 0.6))
    if pts is not None:
        for p, k in zip(pts.xyz[::2], obj_id[::2]):
            add(0.0025, p, (1.0, 0.9, 0.0, 1) if k == 0 else (0.0, 0.9, 0.9, 1))


# --- the window -------------------------------------------------------------------------------------------------
THEME = {"bg": "#eef0f3", "panel": "#ffffff", "border": "#d0d7de", "ink": "#1f2328", "muted": "#59636e",
         "head": "#24292f", "accent": "#0969da", "ok": "#1a7f37", "warn": "#bf8700", "bad": "#cf222e", "off": "#8c959f",
         "table": "#e6e8eb", "grid": "#d5d9de", "tray": "#c8b28e", "tray_rim": "#8c6d46", "cube": "#b42318",
         "demo": "#b6bdc6", "wrist": "#0550ae", "plot": "#f6f8fa"}
HISTORY = 200        # ticks in the history plots
METRICS = (("tips_cube_cm", "Fingertips → cube", "cm", (5, 15)), ("cube_lift_cm", "Cube lifted", "cm", None),
           ("jerk_mm", "Jitter (2nd difference)", "mm", (5, 15)), ("step_mm", "Target step per tick", "mm", (15, 30)),
           ("below_mm", "Target below table", "mm", (0.01, 10)), ("plan_min_z_mm", "Plan lowest tip", "mm", "above"),
           ("phys_min_z_mm", "Hand lowest tip", "mm", "above"), ("tip_err_mm", "Retarget tip error", "mm", (5, 15)),
           ("track_err_mm", "Arm command − flange", "mm", (20, 50)))
LAYOUT_ROWS = (("cube_cm", "Cube position", "cm", 0, "n_cube"), ("tray_cm", "Tray position", "cm", 1, "n_tray"),
               ("tray_yaw_deg", "Tray yaw (mod 180°)", "°", 2, None), ("wrist_cm", "Wrist start", "cm", 3, "n_wrist"))


def window(sh, info):
    import tkinter as tk
    import tkinter.font as tkfont

    T = THEME
    table, halves, demos, tol = info["table"], info["halves"], info.get("demos") or [], info.get("tol")
    root = tk.Tk()
    root.title("Tips policy · simulation")
    root.configure(bg=T["bg"])
    fams = tkfont.families()
    fam = next((f for f in ("Ubuntu Sans", "Ubuntu", "Noto Sans", "DejaVu Sans") if f in fams), "TkDefaultFont")
    mono = next((f for f in ("Ubuntu Sans Mono", "Ubuntu Mono", "DejaVu Sans Mono") if f in fams), "TkFixedFont")
    F = {"title": (fam, 13, "bold"), "sec": (fam, 9, "bold"), "body": (fam, 10), "small": (fam, 9),
         "num": (mono, 10), "btn": (fam, 10, "bold")}

    def panel(parent, heading, **grid):
        outer = tk.Frame(parent, bg=T["panel"], highlightbackground=T["border"], highlightthickness=1)
        outer.grid(**grid, sticky="nsew", padx=6, pady=6)
        tk.Label(outer, text=heading.upper(), font=F["sec"], bg=T["panel"], fg=T["muted"]).pack(anchor="w", padx=12,
                                                                                                pady=(10, 4))
        inner = tk.Frame(outer, bg=T["panel"])
        inner.pack(fill="both", expand=True, padx=12, pady=(0, 10))
        return inner

    def button(parent, text, command, primary=False):
        return tk.Button(parent, text=text, command=command, font=F["btn"], relief="flat", bd=0, padx=16, pady=5,
                         cursor="hand2", bg=T["accent"] if primary else "#f3f4f6", fg="white" if primary else T["ink"],
                         activebackground="#0550ae" if primary else "#e5e7eb",
                         activeforeground="white" if primary else T["ink"], highlightthickness=1,
                         highlightbackground=T["accent"] if primary else T["border"])

    def square(parent):
        c = tk.Canvas(parent, width=10, height=10, bg=T["panel"], highlightthickness=0)
        return c, c.create_rectangle(1, 1, 9, 9, fill=T["off"], outline="")

    # --- header ---------------------------------------------------------------------------------------------
    head = tk.Frame(root, bg=T["head"], padx=14, pady=8)
    head.grid(row=0, column=0, columnspan=2, sticky="ew")
    tk.Label(head, text="Tips policy · simulation", font=F["title"], bg=T["head"], fg="white").pack(side="left")
    tk.Label(head, text="3D scene: MuJoCo viewer window", font=F["small"], bg=T["head"], fg="#9da7b3").pack(side="right")
    sub = tk.Frame(root, bg=T["bg"], padx=14, pady=6)
    sub.grid(row=1, column=0, columnspan=2, sticky="ew")
    tk.Label(sub, text=f"Mode: {info['mode']}     Checkpoint: {info['checkpoint']}", font=F["body"], bg=T["bg"],
             fg=T["muted"]).pack(side="left")
    state_lbl = tk.Label(sub, font=F["btn"], bg=T["bg"])
    state_lbl.pack(side="right")
    time_lbl = tk.Label(sub, font=F["num"], bg=T["bg"], fg=T["muted"])
    time_lbl.pack(side="right", padx=12)

    # --- scene ----------------------------------------------------------------------------------------------
    (tw, th), (tcx, tcy) = table["size"], table["center"]
    left = tk.Frame(root, bg=T["bg"])
    left.grid(row=2, column=0, sticky="nsew")
    scene = panel(left, "Scene — drag cube / tray / hand (+), mouse wheel rotates", row=0, column=0)
    S, PAD = 450.0, 14
    xmin = -0.12                                          # metres behind the base shown (demo wrists start there)
    W, H = int(th * S) + 2 * PAD, int((tcx + tw / 2 - xmin) * S) + 2 * PAD
    canvas = tk.Canvas(scene, width=W, height=H, bg=T["panel"], highlightthickness=0)
    canvas.pack()
    show_demos = tk.IntVar(value=1)
    bar = tk.Frame(scene, bg=T["panel"])
    bar.pack(fill="x", pady=(8, 0))

    def send(code):
        sh["cmd"][0] = code
        sh["cmd"][1] += 1

    button(bar, "Run", lambda: send(1), primary=True).pack(side="left")
    button(bar, "Pause", lambda: send(2)).pack(side="left", padx=6)
    button(bar, "Reset", lambda: send(3)).pack(side="left")
    tk.Checkbutton(bar, text="show demo starts", variable=show_demos, font=F["small"], bg=T["panel"], fg=T["muted"],
                   activebackground=T["panel"], highlightthickness=0, bd=0).pack(side="right")

    hs = panel(left, "Hand start — palm position, rotation from home", row=1, column=0)
    start_vars = []
    for i, (label, unit, lo, hi, res) in enumerate((("x", "m", -0.20, 0.75, 0.005), ("y", "m", -0.45, 0.45, 0.005),
                                                     ("z", "m", 0.0, 0.60, 0.005), ("roll", "°", -90, 90, 1),
                                                     ("pitch", "°", -90, 90, 1), ("yaw", "°", -180, 180, 1))):
        var = tk.DoubleVar(value=sh["start"][i])
        start_vars.append(var)
        r, c = i % 3, 3 * (i // 3)
        tk.Label(hs, text=label, font=F["body"], bg=T["panel"], fg=T["ink"], width=5, anchor="w").grid(row=r, column=c)
        val = tk.Label(hs, font=F["num"], bg=T["panel"], fg=T["ink"], width=8, anchor="e")
        val.grid(row=r, column=c + 2, padx=(2, 14))

        def moved(v, i=i):
            if sh["status"][0] == 0:
                sh["start"][i] = float(v)

        tk.Scale(hs, from_=lo, to=hi, resolution=res, orient="horizontal", length=130, showvalue=False,
                 variable=var, bg="#c8d1da", troughcolor="#eaeef2", activebackground=T["accent"], highlightthickness=0,
                 sliderrelief="flat", sliderlength=14, width=10, bd=0, command=moved).grid(row=r, column=c + 1, pady=2)
        var.val_label, var.fmt = val, ("{:.3f} " if unit == "m" else "{:.0f} ") + unit
    hb = tk.Frame(hs, bg=T["panel"])
    hb.grid(row=3, column=0, columnspan=6, sticky="w", pady=(8, 0))
    button(hb, "Home", lambda: send(5)).pack(side="left")
    button(hb, "Nearest demo's hand", lambda: send(4)).pack(side="left", padx=6)
    hand_lbl = tk.Label(hb, font=F["small"], bg=T["panel"])
    hand_lbl.pack(side="left", padx=8)

    def to_px(x, y):
        return PAD + (tcy + th / 2 - y) * S, H - PAD - (x - xmin) * S

    def from_px(u, v):
        return (H - PAD - v) / S + xmin, tcy + th / 2 - (u - PAD) / S

    def corners(x, y, yaw, half):
        c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
        return [(x + c * dx - s * dy, y + s * dx + c * dy) for dx, dy in
                ((half[0], half[1]), (-half[0], half[1]), (-half[0], -half[1]), (half[0], -half[1]))]

    def poly(pts, **kw):
        return canvas.create_polygon(*[c for p in pts for c in to_px(*p)], **kw)

    def mark(x, y, r, shape, **kw):
        u, v = to_px(x, y)
        if shape == "dot":
            canvas.create_oval(u - r, v - r, u + r, v + r, **kw)
        elif shape == "square":
            canvas.create_rectangle(u - r, v - r, u + r, v + r, **kw)
        else:                                                 # cross
            canvas.create_line(u - r, v, u + r, v, **kw)
            canvas.create_line(u, v - r, u, v + r, **kw)

    drag = {"k": None}
    trail = []

    def obj(k):
        return list(sh["objs"][3 * k:3 * k + 3])

    def draw_map(L):
        canvas.delete("all")
        u0, v0 = to_px(tcx + tw / 2, tcy + th / 2)
        u1, v1 = to_px(tcx - tw / 2, tcy - th / 2)
        canvas.create_rectangle(u0, v0, u1, v1, fill=T["table"], outline=T["grid"])
        for gx in np.arange(0.2, tcx + tw / 2, 0.1):
            a, b = to_px(gx, tcy + th / 2)
            canvas.create_line(a, b, to_px(gx, tcy - th / 2)[0], b, fill=T["grid"])
            canvas.create_text(a + 3, b - 2, anchor="sw", text=f"{gx:.1f}", font=F["small"], fill=T["off"])
        u, v = to_px(0, 0)
        canvas.create_rectangle(u - 16, v - 16, u + 16, v + 16, fill="#d0d7de", outline=T["off"])
        canvas.create_text(u, v + 26, text="robot base", font=F["small"], fill=T["muted"])
        near = L["demo_ep"] if L["valid"] else None
        if show_demos.get():                                  # every demo's start, faint; the nearest outlined
            for e in demos:
                mark(*e["tray"], 3, "square", fill=T["demo"], outline="")
                mark(*e["cube"], 2.5, "dot", fill=T["demo"], outline="")
                mark(*e["wrist"], 3, "cross", fill=T["demo"])
            for e in demos:
                if e["ep"] == near:
                    poly(corners(*e["tray"], e["yaw"], halves[1]), fill="", outline=T["accent"], dash=(4, 3))
                    poly(corners(*e["cube"], 0.0, halves[0]), fill="", outline=T["accent"], dash=(3, 2))
                    mark(*e["wrist"], 6, "cross", fill=T["accent"], width=2)
        poly(corners(*obj(1), halves[1]), fill=T["tray"], outline=T["tray_rim"], width=2)
        poly(corners(*obj(0), halves[0]), fill=T["cube"], outline="#7a1712")
        if L["valid"]:
            mark(L["wrist_x"], L["wrist_y"], 7, "cross", fill=T["wrist"], width=3)
        if len(trail) > 1:
            canvas.create_line(*[c for p in trail for c in to_px(*p)], fill=T["accent"], width=2)
        if trail:
            mark(*trail[-1], 5, "dot", fill=T["accent"], outline="white")
        y = H - PAD - 2
        for text, col in (("■ tray / ● cube / + wrist: demo starts", T["off"]), ("dashed: nearest demo", T["accent"]),
                          ("+ wrist now   — fingertips", T["wrist"])):
            canvas.create_text(PAD + 4, y, anchor="sw", text=text, font=F["small"], fill=col)
            y -= 14

    def hit(x, y):
        for k in (0, 1):
            ox, oy, yaw = obj(k)
            c, s = np.cos(np.deg2rad(yaw)), np.sin(np.deg2rad(yaw))
            if abs(c * (x - ox) + s * (y - oy)) <= halves[k][0] and abs(-s * (x - ox) + c * (y - oy)) <= halves[k][1]:
                return k
        return None

    def press(e):
        L = dict(zip(LAYOUT_FIELDS, sh["layout"][:]))
        u, v = to_px(L["wrist_x"], L["wrist_y"])
        if L["valid"] and abs(e.x - u) < 12 and abs(e.y - v) < 12:       # the hand: grabbed at its wrist marker
            drag["k"], drag["from"] = "hand", (from_px(e.x, e.y), list(sh["start"][:2]))
        else:
            drag["k"] = hit(*from_px(e.x, e.y))

    def motion(e):
        if drag["k"] is None or sh["status"][0] != 0:
            return
        x, y = from_px(e.x, e.y)
        if drag["k"] == "hand":
            (x0, y0), (sx, sy) = drag["from"]
            sh["start"][:2] = [sx + x - x0, sy + y - y0]
        else:
            sh["objs"][3 * drag["k"]:3 * drag["k"] + 2] = [x, y]

    def wheel(e, step):
        k = hit(*from_px(e.x, e.y))
        if k is not None and sh["status"][0] == 0:
            sh["objs"][3 * k + 2] = (sh["objs"][3 * k + 2] + step) % 360

    canvas.bind("<ButtonPress-1>", press)
    canvas.bind("<B1-Motion>", motion)
    canvas.bind("<ButtonRelease-1>", lambda e: drag.update(k=None))
    canvas.bind("<Motion>", lambda e: canvas.config(cursor="fleur" if near_hand(e) else ""))

    def near_hand(e):
        L = dict(zip(LAYOUT_FIELDS, sh["layout"][:]))
        u, v = to_px(L["wrist_x"], L["wrist_y"])
        return L["valid"] and abs(e.x - u) < 12 and abs(e.y - v) < 12
    canvas.bind("<Button-4>", lambda e: wheel(e, 5))
    canvas.bind("<Button-5>", lambda e: wheel(e, -5))
    canvas.bind("<MouseWheel>", lambda e: wheel(e, 5 if e.delta > 0 else -5))

    # --- right column ---------------------------------------------------------------------------------------
    right = tk.Frame(root, bg=T["bg"])
    right.grid(row=2, column=1, sticky="nsew")

    lay = panel(right, f"Start layout vs demos ({len(demos)} episodes)", row=0, column=0)
    for c, text in enumerate(("Part", "Nearest demo", "Tolerance", "Demos within", "")):
        tk.Label(lay, text=text, font=F["small"], bg=T["panel"], fg=T["muted"]).grid(row=0, column=c, sticky="w",
                                                                                      padx=(0, 14))
    lay_rows = {}
    for r, (key, label, unit, ti, nkey) in enumerate(LAYOUT_ROWS, start=1):
        tk.Label(lay, text=label, font=F["body"], bg=T["panel"], fg=T["ink"]).grid(row=r, column=0, sticky="w",
                                                                                   padx=(0, 14))
        d = tk.Label(lay, font=F["num"], bg=T["panel"], fg=T["ink"], width=9, anchor="e")
        d.grid(row=r, column=1, sticky="e", padx=(0, 14))
        tk.Label(lay, text=f"{tol[ti]:.0f} {unit}" if tol else "–", font=F["num"], bg=T["panel"], fg=T["muted"],
                 width=7, anchor="e").grid(row=r, column=2, sticky="e", padx=(0, 14))
        n = tk.Label(lay, font=F["num"], bg=T["panel"], fg=T["ink"], width=9, anchor="e")
        n.grid(row=r, column=3, sticky="e", padx=(0, 14))
        sq = square(lay)
        sq[0].grid(row=r, column=4)
        lay_rows[key] = (d, n, sq, unit, ti, nkey)
    verdict = tk.Label(lay, font=F["btn"], bg=T["panel"], anchor="w", justify="left")
    verdict.grid(row=len(LAYOUT_ROWS) + 1, column=0, columnspan=5, sticky="w", pady=(8, 0))
    verdict2 = tk.Label(lay, font=F["small"], bg=T["panel"], fg=T["muted"], anchor="w", justify="left")
    verdict2.grid(row=len(LAYOUT_ROWS) + 2, column=0, columnspan=5, sticky="w")

    met = panel(right, "Run metrics", row=1, column=0)
    met_rows = {}
    for i, (key, label, unit, _) in enumerate(METRICS):
        r, c = i % 5, 3 * (i // 5)
        sq = square(met)
        sq[0].grid(row=r, column=c, padx=(0 if c == 0 else 18, 6))
        tk.Label(met, text=label, font=F["body"], bg=T["panel"], fg=T["ink"]).grid(row=r, column=c + 1, sticky="w")
        v = tk.Label(met, font=F["num"], bg=T["panel"], fg=T["ink"], width=10, anchor="e")
        v.grid(row=r, column=c + 2, sticky="e")
        met_rows[key] = (v, sq, unit)
    flags = tk.Label(met, font=F["small"], bg=T["panel"], fg=T["muted"], anchor="w", justify="left")
    flags.grid(row=5, column=0, columnspan=6, sticky="w", pady=(8, 0))

    hist_panel = panel(right, "History (last 20 s)", row=2, column=0)
    PW, PH = 470, 54
    plots = {}
    for key, label in (("jerk_mm", "Jitter (mm)"), ("plan_min_z_mm", "Plan lowest tip above table (mm)")):
        tk.Label(hist_panel, text=label, font=F["small"], bg=T["panel"], fg=T["muted"]).pack(anchor="w")
        c = tk.Canvas(hist_panel, width=PW, height=PH, bg=T["plot"], highlightthickness=1,
                      highlightbackground=T["border"])
        c.pack(pady=(0, 6))
        plots[key] = c
    hist = {k: [] for k in plots}

    settings = panel(right, "Settings", row=3, column=0)
    specs = (("delay_ms", "Arm delay", "ms", 0, 500, 10), ("lag_ms", "Arm lag (time constant)", "ms", 0, 500, 10),
             ("replan", "Replan every", "ticks", 1, 30, 1), ("lookahead_ms", "Lookahead", "ms", 0, 1000, 50),
             ("ramp_ms", "Chunk fade-in", "ms", 0, 1000, 50), ("speed", "Speed", "×", 0.1, 3.0, 0.1))
    for r, (key, label, unit, lo, hi, res) in enumerate(specs):
        i = SETTINGS.index(key)
        tk.Label(settings, text=label, font=F["body"], bg=T["panel"], fg=T["ink"]).grid(row=r // 2, column=3 * (r % 2),
                                                                                        sticky="w", padx=(0, 6))
        val = tk.Label(settings, font=F["num"], bg=T["panel"], fg=T["ink"], width=9, anchor="w")
        val.grid(row=r // 2, column=3 * (r % 2) + 2, sticky="w", padx=(4, 12))

        def changed(v, i=i, val=val, unit=unit, res=res):
            sh["set"][i] = float(v)
            val.config(text=f"{float(v):.{1 if res < 1 else 0}f} {unit}")

        s = tk.Scale(settings, from_=lo, to=hi, resolution=res, orient="horizontal", length=120, showvalue=False,
                     bg="#c8d1da", troughcolor="#eaeef2", activebackground=T["accent"], highlightthickness=0,
                     sliderrelief="flat", sliderlength=14, width=10, bd=0, command=changed)
        s.set(sh["set"][i])
        changed(sh["set"][i])
        s.grid(row=r // 2, column=3 * (r % 2) + 1, pady=3)
    tk.Label(settings, text="Delay, lag and speed apply immediately; chunk settings at the next Run after Reset.",
             font=F["small"], bg=T["panel"], fg=T["muted"]).grid(row=3, column=0, columnspan=6, sticky="w", pady=(6, 0))

    def level(v, rule):
        if rule is None:
            return T["ok"] if v > 2 else T["off"]
        if rule == "above":
            return T["ok"] if v > 10 else T["warn"] if v > 0 else T["bad"]
        return T["ok"] if v < rule[0] else T["warn"] if v < rule[1] else T["bad"]

    def plot(c, v, key):
        c.delete("all")
        if len(v) < 2:
            return
        lo, hi = (min(min(v), 0.0), max(max(v), 1.0)) if key == "plan_min_z_mm" else (0.0, max(max(v), 5.0))
        y = lambda x: PH - 6 - (PH - 12) * (x - lo) / (hi - lo or 1)
        if key == "plan_min_z_mm":
            c.create_line(0, y(0), PW, y(0), fill=T["bad"], dash=(3, 3))
        c.create_line(*[q for i, x in enumerate(v) for q in (PW * i / (HISTORY - 1), y(x))], fill=T["accent"], width=1.5)
        c.create_text(PW - 4, 3, anchor="ne", text=f"now {v[-1]:.1f}   max {max(v):.1f}", font=F["small"],
                      fill=T["muted"])

    last_t = [None]

    def poll():
        if info.get("parent") and os.getppid() != info["parent"]:     # the sim is gone
            root.destroy()
            return
        s = dict(zip(STATUS, sh["status"][:]))
        L = dict(zip(LAYOUT_FIELDS, sh["layout"][:]))
        reflex = s["reflex"] > 0
        state_lbl.config(text="ARM STOPPED" if reflex else "RUNNING" if s["running"] else "PAUSED" if s["t"] else "READY",
                         fg=T["bad"] if reflex else T["ok"] if s["running"] else T["muted"])
        time_lbl.config(text=f"t = {s['t']:5.1f} s   plans {s['plans']:.0f}")
        if s["t"] == 0:
            trail.clear()
            for k in hist:
                hist[k].clear()
            for v, (c, it), _ in met_rows.values():
                v.config(text="–")
                c.itemconfig(it, fill=T["off"])
        elif s["t"] != last_t[0]:
            trail.append((s["tips_x"], s["tips_y"]))
            del trail[:-300]
            for k in hist:
                hist[k] = (hist[k] + [s[k]])[-HISTORY:]
            for key, _, unit, rule in METRICS:
                v, (c, it), _ = met_rows[key]
                v.config(text=f"{s[key]:8.1f} {unit}")
                c.itemconfig(it, fill=level(s[key], rule))
        last_t[0] = s["t"]
        names = [f"j{i + 1}" for i in range(7) if int(s["margin_joints"]) >> i & 1]
        flags.config(text=f"Cube in tray: {'yes' if s['cube_in_tray'] else 'no'}     Joints on safety margin: "
                          f"{' '.join(names) if names else 'none'}     Ticks with target below table: {s['below_ticks']:.0f}")
        if L["valid"] and tol:
            for key, (d, n, (c, it), unit, ti, nkey) in lay_rows.items():
                ratio = L[key] / tol[ti]
                d.config(text=f"{L[key]:6.1f} {unit}")
                n.config(text=f"{L[nkey]:.0f}" if nkey else "")
                c.itemconfig(it, fill=T["ok"] if ratio <= 1 else T["warn"] if ratio <= 2 else T["bad"])
            w = L["worst_ratio"]
            text, col = (("Within the demo layouts", T["ok"]) if w <= 1 else ("Near the demo layouts", T["warn"])
                         if w <= 2 else ("Outside the demo layouts", T["bad"]))
            verdict.config(text=f"{text}  ·  nearest demo: episode {L['demo_ep']:.0f}, worst part {w:.1f}× tolerance",
                           fg=col)
            verdict2.config(text=f"Demos matching all parts within tolerance: {L['n_all']:.0f} / {len(demos)}"
                                 + ("     (frozen at the start of the run)" if s["t"] > 0 else "     (live)"))
        for key, c in plots.items():
            plot(c, hist[key], key)
        for i, var in enumerate(start_vars):                    # follow edits made elsewhere (Home, demo, map)
            if abs(var.get() - sh["start"][i]) > 1e-6:
                var.set(sh["start"][i])
            var.val_label.config(text=var.fmt.format(sh["start"][i]))
        ok, wrist = sh["hand"][:]
        hand_lbl.config(text={1: f"wrist {wrist:.0f}°", 2: f"wrist {wrist:.0f}° · moved only part of the way (arm reach)",
                              0: "not reachable by the arm: kept the last start",
                              -1: "in the table: kept the last start"}[int(ok)],
                        fg=T["muted"] if ok == 1 else T["warn"] if ok == 2 else T["bad"])
        draw_map(L)
        root.after(120, poll)

    poll()
    root.mainloop()


if __name__ == "__main__":
    # end with os._exit once main() has cleaned up: GLFW's Wayland/EGL teardown at interpreter exit segfaults after the
    # MuJoCo viewer closed (reproduced with a bare mujoco.viewer.launch_passive on this machine, 2026-12-10)
    import traceback

    def _interrupt(*_):                    # the first Ctrl-C interrupts, later ones wait for the cleanup
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _interrupt)   # (the viewer loop installs its own: stop and clean up)
    try:
        code = main()
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) or e.code is None else 1
        if not isinstance(e.code, int) and e.code is not None:
            print(e.code, file=sys.stderr)
    except KeyboardInterrupt:              # Ctrl-C before the viewer loop (it handles its own)
        print("interrupted", file=sys.stderr)
        code = 130
    except BaseException:                  # noqa: BLE001  print it, then the same exit
        traceback.print_exc()
        code = 1
    release_shm()
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(code or 0)
