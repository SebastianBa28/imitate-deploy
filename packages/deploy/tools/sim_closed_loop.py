"""Offline closed loop: the station's policy (policy.plugin, e.g. PointTrackPolicy) against a modelled arm, no ROS.

Separates the policy and the ensemble settings from the real controller: with --arm ideal the flange reaches every
command at once, so a bad approach or an early grasp is the policy's (or the settings'); with --arm fitted the arm
trails its command like the real one (delay, speed limit, steady offset), so the difference between the two is the
controller's share. The hand follows its command exactly in both. The objects stay where they were recorded.

    cd packages/deploy
    export IMITATE_DEPLOY_CONFIG=config/station_palm_grasp.yaml
    pixi run --as-is -e station python tools/sim_closed_loop.py --scene /path/run.npz --arm ideal
    pixi run --as-is -e station python tools/sim_closed_loop.py --scene run.npz --arm fitted --lag-s 0.4 \\
        --vmax 0.05 --offset 0.008 --sweep time_scale=1,2,4 --sweep lookahead_s=0.1,0.4 --out /tmp/sims

--scene: a tools/record_run.py file; its object points at the first running tick (or --scene-t seconds after the
recording starts) are the scene. Start pose: arm.home + hand.NEUTRAL (or --start-from-recording: the measured
flange at that time). --set / --sweep take the live-tunable ensemble settings (PointTrackPolicy.TUNABLE).
Each run prints one line; with --out each run is saved in tools/record_run.py's format (tools/grasp_timing.py reads
it). Uses the GPU like policy_node: fine next to a running station, but it competes with its tracker.
"""
import argparse
import importlib
import itertools
import json
import os

import numpy as np

from deploy import config as cfg
from deploy.policies.base import ObjectPoints, Observation
from kinematics import hand

DT_SUB = 3       # arm model substeps per policy tick


def load_policy(conf):
    module, cls = conf["policy"]["plugin"].split(":")
    return getattr(importlib.import_module(module), cls)(conf["policy"].get("checkpoint"), conf)


def scene_from(path, t_rel=None):
    d = np.load(path, allow_pickle=True)
    objs = d["objects"] if "objects" in d.files else []
    if not len(objs):
        raise SystemExit(f"{path}: no object points (record with tools/record_run.py)")
    t_first = min(o[0] for o in objs)
    if t_rel is not None:
        t_want = t_first + t_rel
    else:
        run = [t for t, s in d["status"] if s == "running"] if len(d["status"]) else []
        t_want = run[0] if run else t_first
    o = min(objs, key=lambda o: abs(o[0] - t_want) if o[0] <= t_want + 0.5 else 1e9)
    meas = d["meas"]
    m = meas[np.argmin(np.abs(meas[:, 0] - o[0]))] if len(meas) else None
    return np.asarray(o[1], np.float64), np.asarray(o[2]), (None if m is None else (m[2:5], m[5:9]))


class Arm:
    """ideal: at the command at once. fitted: follows the command delayed by lag_s, at most vmax m/s, and stops
    offset m short of it (the steady error measured on the robot); the orientation follows the delayed command."""

    def __init__(self, kind, pos, quat, lag_s=0.4, vmax=0.05, offset=0.008):
        self.kind, self.lag_s, self.vmax, self.offset = kind, lag_s, vmax, offset
        self.pos, self.quat = np.asarray(pos, np.float64).copy(), np.asarray(quat, np.float64).copy()
        self.hist = []          # (t, pos, quat) of the commands

    def step(self, t, dt, cmd_pos, cmd_quat):
        self.hist.append((t, np.asarray(cmd_pos, np.float64), np.asarray(cmd_quat, np.float64)))
        if self.kind == "ideal":
            self.pos, self.quat = self.hist[-1][1].copy(), self.hist[-1][2].copy()
            return [(t, self.pos.copy(), self.quat.copy())]
        out = []
        for k in range(1, DT_SUB + 1):
            ts = t + dt * k / DT_SUB
            past = [h for h in self.hist if h[0] <= ts - self.lag_s]
            if past:
                _, tp, tq = past[-1]
                e = tp - self.pos
                dist = float(np.linalg.norm(e))
                move = min(self.vmax * dt / DT_SUB, max(0.0, dist - self.offset))
                if dist > 0:
                    self.pos = self.pos + e / dist * move
                self.quat = tq.copy()
            out.append((ts, self.pos.copy(), self.quat.copy()))
        return out


def to_json(debug, status="running"):
    d = {"status": status}
    for k, v in (debug or {}).items():
        d[k] = np.round(np.asarray(v, dtype=np.float64), 5).tolist() if np.ndim(v) else float(v)
    return json.dumps(d)


def run(policy, conf, scene, start, arm_kind, arm_args, params, duration, cube_index):
    xyz, obj_id, _ = scene
    pc, ac = conf["policy"], conf["arm"]
    dt = 1.0 / float(pc["hz"])
    ws = ac["workspace"]
    lo, hi = np.array([ws[a][0] for a in "xyz"]), np.array([ws[a][1] for a in "xyz"])
    pos, quat = start
    arm = Arm(arm_kind, pos, quat, **arm_args)
    hand_q = np.asarray(hand.NEUTRAL_RAD, np.float64).copy()
    t = 1000.0
    objects = ObjectPoints(xyz=xyz, obj_id=obj_id, t=t)
    obs = Observation(t=t, hand_q=hand_q.copy(), arm_pos=arm.pos.copy(), arm_quat=arm.quat.copy(), objects=objects)
    policy.reset(obs)
    if params:
        policy.set_params(params)
    rows, cmd_rows, meas_rows = [], [], []
    for i in range(int(round(duration / dt))):
        objects.t = t
        obs = Observation(t=t, hand_q=hand_q.copy(), arm_pos=arm.pos.copy(), arm_quat=arm.quat.copy(), objects=objects)
        a = policy.act(obs)
        if a.hand_q is not None:
            hand_q = hand.clamp_rad(np.asarray(a.hand_q, np.float64))
        if a.arm_pos is not None:
            cp = np.clip(np.asarray(a.arm_pos, np.float64), lo, hi)
            cq = np.asarray(a.arm_quat, np.float64)
            cq = cq / np.linalg.norm(cq)
            cmd_rows.append([t, t, *cp, *cq, 1])
            for ts, p, q in arm.step(t, dt, cp, cq):
                meas_rows.append([ts, ts, *p, *q, 1])
        rows.append((t, to_json(getattr(policy, "debug", None))))
        t += dt
    return rows, np.array(cmd_rows), np.array(meas_rows)


def summarize(rows, cube_index):
    xs = [json.loads(s) for _, s in rows]
    xs = [x for x in xs if "palm_now" in x]
    if not xs:
        return "no grasp-timing debug fields (palm_now): old policy code?"
    cube = np.asarray(xs[0]["obj_centers"])[cube_index]
    palm = np.array([x["palm_now"] for x in xs])
    d_xy = np.linalg.norm(palm[:, :2] - cube[:2], axis=1)
    j = int(np.argmin(d_xy))
    out = f"closest xy {d_xy[j] * 100:5.1f} cm at {j / 10:4.1f} s (height {(palm[j, 2] - cube[2]) * 100:+5.1f} cm)"
    on = [i for i, x in enumerate(xs) if x.get("grasp_on", 0) >= 0.5]
    if on:
        i = on[0]
        tgt = np.asarray(xs[i]["target_center"])
        out += (f" | grasp onset {i / 10:4.1f} s: palm->cube {np.linalg.norm(palm[i] - cube) * 100:5.1f} cm"
                f" (target {np.linalg.norm(tgt - cube) * 100:5.1f} cm)")
    else:
        out += " | no grasp"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--scene", required=True, help="tools/record_run.py recording with object points")
    ap.add_argument("--scene-t", type=float, help="seconds after the recording's first object points (default: Start)")
    ap.add_argument("--start-from-recording", action="store_true", help="start at the measured flange, not arm.home")
    ap.add_argument("--arm", choices=("ideal", "fitted"), default="ideal")
    ap.add_argument("--lag-s", type=float, default=0.4)
    ap.add_argument("--vmax", type=float, default=0.05, help="m/s")
    ap.add_argument("--offset", type=float, default=0.008, help="m")
    ap.add_argument("--duration", type=float, default=30.0)
    ap.add_argument("--set", action="append", default=[], help="key=value (window_s, k, lookahead_s, replan_every, "
                                                                "time_scale)")
    ap.add_argument("--sweep", action="append", default=[], help="key=v1,v2,...: one run per combination")
    ap.add_argument("--out", help="directory: save each run as an .npz (tools/grasp_timing.py)")
    a = ap.parse_args()

    conf = cfg.load()
    cube_index = int((conf["policy"].get("carry") or {}).get("cube_index", 0))
    scene = scene_from(a.scene, a.scene_t)
    home = conf["arm"]["home"]
    start = scene[2] if a.start_from_recording and scene[2] else (np.array(home[:3]), np.array(home[3:]))
    base = {k: float(v) for k, v in (s.split("=", 1) for s in a.set)}
    grid = [(k, [float(x) for x in v.split(",")]) for k, v in (s.split("=", 1) for s in a.sweep)]
    combos = [dict(zip([k for k, _ in grid], vals)) for vals in itertools.product(*[v for _, v in grid])] or [{}]
    policy = load_policy(conf)
    print(f"policy {conf['policy']['plugin']} {conf['policy'].get('checkpoint')}, arm {a.arm}"
          + (f" (lag {a.lag_s} s, vmax {a.vmax} m/s, offset {a.offset * 1e3:.0f} mm)" if a.arm == "fitted" else "")
          + f", {len(scene[0])} object points")
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    for c in combos:
        params = {**base, **c}
        rows, cmd, meas = run(policy, conf, scene, start, a.arm,
                              {"lag_s": a.lag_s, "vmax": a.vmax, "offset": a.offset} if a.arm == "fitted" else {},
                              params, a.duration, cube_index)
        used = policy.params() if hasattr(policy, "params") else params
        print(f"{json.dumps(used)}: {summarize(rows, cube_index)}")
        if a.out:
            name = "_".join(f"{k}{v:g}" for k, v in sorted(params.items())) or "default"
            path = os.path.join(a.out, f"sim_{a.arm}_{name}.npz")
            np.savez(path, cmd=cmd, meas=meas, debug=np.array(rows, dtype=object), metrics=np.array([], dtype=object),
                     states=np.array([(0.0, json.dumps({"status": "running", "params": used}))], dtype=object),
                     status=np.array([(1000.0, "running")], dtype=object), objects=np.array([], dtype=object))


if __name__ == "__main__":
    main()
