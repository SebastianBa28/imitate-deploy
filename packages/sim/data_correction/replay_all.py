"""Replay every lab demo on the sim2real-fitted sim and say which ones put the cube in the tray (data correction, step 1).

Each demo runs tips_sim.py --arm --replay-demo EP --headless (the recorded hand as the policy's output, the objects
where the demo had them, the Franka with the Dec 12 arm fit, the fitted ORCA servos, physical grasping only) in its own
process; its per-tick log goes to OUT/logs/ep<EP>.npz and one row per demo to OUT/results.jsonl.

Outcome per demo (the sim's, not the human's: every demo was a success in the lab):
  success       cube in the tray at the end
  no_start      tips_sim could not place the hand at the demo's start (out of reach / in the table)
  no_reach      the fingertips never came within --reach-cm of the cube
  no_lift       reached the cube, never lifted it --lift-cm
  dropped       lifted it, but it did not end in the tray

    cd packages/deploy
    export IMITATE_DEPLOY_OVERRIDES=config/sim_fp.yaml:config/sim_lab.yaml:config/sim_s2r.yaml:config/sim_s2r_lab.yaml
    pixi run -e sim-policy python ../sim/data_correction/replay_all.py --out ../sim/data_correction/runs/base
    pixi run -e sim-policy python ../sim/data_correction/replay_all.py --episodes 0 1 2 --out /tmp/dc
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TIPS_SIM = HERE.parent / "tips_sim.py"
DEPLOY = HERE.parents[1] / "deploy"
SIM_PYTHON = os.environ.get("SIM_PYTHON", sys.executable)   # the sim-policy pixi env's python (vlm.py runs in uv)


def demos(conf_overrides):
    """{episode: demo entry} from sim.demo_starts of the config tips_sim will load."""
    os.environ["IMITATE_DEPLOY_OVERRIDES"] = conf_overrides
    sys.path.insert(0, str(DEPLOY))
    from deploy import config as cfg

    conf = cfg.load()
    return {e["episode"]: e for e in json.loads(cfg.resolve(conf["sim"]["demo_starts"]).read_text())["episodes"]}


def human(e):
    """What the human did with the cube in the demo (lift, distance moved; cm)."""
    cp = np.array([c for c in e["cube_path"] if c is not None])
    return {"human_lift_cm": round(float(cp[:, 2].max() - cp[0, 2]) * 100, 1),
            "human_moved_cm": round(float(np.linalg.norm(cp[-1, :2] - cp[0, :2])) * 100, 1)}


def metrics(log, reach_cm, lift_cm):
    cube, tips = log["cube"], log["tips"]
    n = min(len(cube), len(tips))
    reach = np.linalg.norm(tips[:n].mean(1) - cube[:n], axis=1) * 100
    lift = (cube[:, 2] - cube[0, 2]) * 100
    lag = np.linalg.norm(log["flange_cmd"][:, :3] - log["flange"][:, :3], axis=1) * 1e3
    near = np.flatnonzero(reach < reach_cm)
    touch = np.flatnonzero(np.char.find(log["contacts"].astype(str), "cube") >= 0)
    r = {"in_tray": bool(log["in_tray"][-1]), "closest_cm": round(float(reach.min()), 1),
         "lift_cm": round(float(lift.max()), 1), "moved_cm": round(float(np.linalg.norm(cube[-1, :2] - cube[0, :2])) * 100, 1),
         "t_near_s": None if not len(near) else round(float(log["t"][near[0]]), 1),
         "t_touch_s": None if not len(touch) else round(float(log["t"][touch[0]]), 1),
         "arm_lag_p50_mm": round(float(np.median(lag)), 1), "arm_lag_max_mm": round(float(lag.max()), 1),
         "ik_p95_mm": round(float(np.percentile(log["tip_err_mm"], 95)), 1),
         "below_table_ticks": int((log["below_table_mm"] > 0).sum())}
    r["outcome"] = ("success" if r["in_tray"] else "no_reach" if reach.min() >= reach_cm
                    else "no_lift" if lift.max() < lift_cm else "dropped")
    return r


def run_one(ep, e, a, extra=(), name=None):
    """One replay of demo ep (extra: more tips_sim arguments, e.g. a correction); its row, log at logs/<name>.npz."""
    log_path = a.out / "logs" / f"{name or f'ep{ep}'}.npz"
    duration = len(e["frames"]) / 10 + a.extra_s
    cmd = [SIM_PYTHON, str(TIPS_SIM), "--arm", "--replay-demo", str(ep), "--headless", "--duration",
           f"{duration:.1f}", "--log", str(log_path), *extra]
    p = subprocess.run(cmd, capture_output=True, text=True, cwd=DEPLOY, env=dict(os.environ, MUJOCO_GL="egl"))
    out = p.stdout + p.stderr
    row = {"episode": ep, "frames": len(e["frames"]), **human(e)}
    if p.returncode != 0 or not log_path.exists():
        row.update(outcome="error", error=out.strip().splitlines()[-1:] if out.strip() else [f"exit {p.returncode}"])
        return row
    if "looking for the closest one that works" in out or "not even arm.home works" in out:
        row["start_note"] = next(l for l in out.splitlines() if "hand start" in l or "arm.home" in l)
    log = dict(np.load(log_path))
    row.update(metrics(log, a.reach_cm, a.lift_cm))
    if "start_note" in row and row["outcome"] != "success":
        row["outcome"] = "no_start"
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--episodes", type=int, nargs="+", help="default: every demo in sim.demo_starts")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--extra-s", type=float, default=4.0, help="sim time after the demo's last frame (cube settles)")
    ap.add_argument("--reach-cm", type=float, default=5.0)
    ap.add_argument("--lift-cm", type=float, default=2.0)
    a = ap.parse_args()

    overrides = os.environ.get("IMITATE_DEPLOY_OVERRIDES")
    if not overrides:
        sys.exit("set IMITATE_DEPLOY_OVERRIDES (see the docstring)")
    eps = demos(overrides)
    todo = a.episodes or sorted(eps)
    a.out = a.out.resolve()
    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    (a.out / "config.json").write_text(json.dumps({"overrides": overrides, "args": {k: str(v) for k, v in vars(a).items()}},
                                                  indent=1))
    rows = []
    with ThreadPoolExecutor(a.workers) as pool, open(a.out / "results.jsonl", "w") as f:
        for row in pool.map(lambda ep: run_one(ep, eps[ep], a), todo):
            rows.append(row)
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"ep {row['episode']:3d}  {row['outcome']:8s}  closest {row.get('closest_cm', '-'):>5} cm  lift "
                  f"{row.get('lift_cm', '-'):>5} cm  arm lag max {row.get('arm_lag_max_mm', '-'):>6} mm"
                  f"{'  ' + row['start_note'] if 'start_note' in row else ''}", flush=True)

    counts = {}
    for r in rows:
        counts[r["outcome"]] = counts.get(r["outcome"], 0) + 1
    print(f"\n{len(rows)} demos: " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items(), key=lambda kv: -kv[1])))
    print(f"wrote {a.out / 'results.jsonl'}")


if __name__ == "__main__":
    main()
