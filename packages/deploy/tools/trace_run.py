"""One robot run traced back to the human demonstration it came from: demo keyframes -> skill numbers -> this
layout -> the robot's plan -> what the arm did. Writes Markdown.

    cd packages/deploy
    python tools/trace_run.py                                  # the last finished Aria run in .cache/scripted_runs.jsonl
    python tools/trace_run.py --run -3                         # another line of the run log (index, as in Python)
    python tools/trace_run.py --out results/trace_example.md   # save it
    IMITATE_DEPLOY_CONFIG=config/station_scripted_tin.yaml python tools/trace_run.py   # another task's log and skill

Needs numpy and pyyaml. Every number comes from two files: the skill (config/skill_aria.yaml, written by
tools/extract_skill.py from the demo) and the run's line in the run log (written by deploy/policies/scripted_pick.py).

How to read it:
  1. The demonstration: the human palm at each keyframe, relative to the cube (approach, grasp, lift) or to the tray
     (place, release). These come straight from the Aria hand tracking and the FoundationPose object poses.
  2. The skill: the few numbers taken from them (palm tilt, finger direction to the nearest face, approach direction,
     lift height, where the cube goes in the tray).
  3. This run's layout: the cube and tray where the tracker saw them before the arm moved.
  4. The demonstration put on this layout: the human palm keyframes composed with the run's cube / tray pose
     (T_base_object @ T_object_palm). The cube looks the same every 90 deg, so the demo is turned to the face the robot
     chose. This is where the human hand would have been for this layout.
  5. The robot's plan and the side-by-side check: the approach direction, lift height and release point of the demo
     on this layout against the robot's waypoints. Differences come from the robot's own rules (min_approach_deg,
     clearances, tilt reduced to clear table and tray), which the plan records.
  6. What the arm did: outcome, time, retries, corrections at the grasp point.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import yaml

DEPLOY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DEPLOY), str(DEPLOY.parent)]
from deploy import config as cfg  # noqa: E402

CUBE_KEYS = ("approach", "grasp", "lift")
TRAY_KEYS = ("place", "release")


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0, 0.0], [np.sin(a), np.cos(a), 0.0, 0.0], [0, 0, 1.0, 0], [0, 0, 0, 1.0]])


def heading(T):
    """The fingers' direction in the horizontal plane (deg; palm z axis = along the fingers)."""
    return float(np.degrees(np.arctan2(T[1, 2], T[0, 2])))


def wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / np.linalg.norm(v)


def angle(u, v):
    return float(np.degrees(np.arccos(np.clip(unit(u) @ unit(v), -1, 1))))


def mm(v):
    return "(" + ", ".join(f"{1e3 * x:.0f}" for x in v) + ")"


def pose4(rows):
    T = np.eye(4)
    T[:3] = np.asarray(rows, dtype=float)
    return T


def pick_run(runs, index):
    if index is not None:
        return runs[index], index % len(runs)
    # the robot's own end check: "cube in the tray", else "cube not seen in the tray" (often a stale tracked pose)
    for outcome in ("cube in the tray", "cube not seen in the tray"):
        for i in range(len(runs) - 1, -1, -1):
            r = runs[i]
            if r["method"] == "aria" and r["outcome"] == outcome and r.get("plan"):
                return r, i
    raise SystemExit("no finished Aria run in the log: pass --run N")


def main():
    conf = cfg.load(DEPLOY / os.environ.get("IMITATE_DEPLOY_CONFIG", "config/station_scripted.yaml"))
    s = conf["policy"]["scripted"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default=str(cfg.resolve(s["runs_file"])), help="run log (default: policy.scripted.runs_file)")
    ap.add_argument("--run", type=int, help="line of the run log (default: the last finished Aria run)")
    ap.add_argument("--skill", default=str(cfg.resolve(s["skill_file"])))
    ap.add_argument("--out", help="write the Markdown here (default: print it)")
    a = ap.parse_args()

    runs = [json.loads(x) for x in Path(a.runs).read_text().splitlines() if x.strip()]
    run, i = pick_run(runs, a.run)
    if run["method"] != "aria" or not run.get("plan") or run.get("cube") is None:
        raise SystemExit(f"run {i} has no Aria plan to trace (method {run['method']}, outcome {run['outcome']})")
    if run["plan"].get("task") == "pour":
        raise SystemExit("pour runs are not traced by this tool (their plan is in the pour frame, see pour.py)")
    skill = yaml.safe_load(Path(a.skill).read_text())
    src, g, kf = skill["source"], skill["grasp"], skill["keyframes"]
    if run.get("skill") and {k: run["skill"].get(k) for k in ("episode", "recording")} != \
            {k: src.get(k) for k in ("episode", "recording")}:
        print(f"warning: the run used a skill from {run['skill']}, {a.skill} is from {src}", file=sys.stderr)

    cube, box, plan = np.asarray(run["cube"]), np.asarray(run["box"]), run["plan"]
    way = {n: np.asarray(w[:3]) for n, w in plan["waypoints"].items()}
    W = {k: pose4(kf[k]["wrist_pose"]) for k in kf}

    # the demo turned to the cube face the robot chose (the cube looks the same every 90 deg)
    turns = [rot_z(k * np.pi / 2) for k in range(4)]
    turn = min(turns, key=lambda Z: abs(wrap(heading(cube @ Z @ W["grasp"]) - plan["finger_yaw_deg"])))
    on = {k: (cube @ turn if k in CUBE_KEYS else box) @ W[k] for k in W}

    demo_app = on["approach"][:3, 3] - on["grasp"][:3, 3]
    robot_app = way["above"] - way["grasp"]
    drop = (box @ np.append(skill["place"]["cube_in_tray_m"], 1.0))[:3]
    tilt = plan["tilt_used"]

    L = []
    w = L.append
    w(f"# Trace: Aria demonstration -> robot run ({run['time']})\n")
    w(f"Run {i} of `{Path(a.runs).name}`, skill `{Path(a.skill).name}`. Frames: base = the Franka base; cube / tray ="
      " the object's mesh frame (origin at the bottom centre, z up). Positions in mm.\n")

    w("## 1. The demonstration\n")
    hub = f", Hugging Face `{src['hub']}`" if src.get("hub") else ""
    w(f"Dataset `{src['dataset']}`{hub}, episode {src['episode']} (recording `{src['recording']}`), keyframes"
      f" {src.get('keyframes', 'automatic')}. The human palm (from the Aria hand tracking) relative to the object"
      " (from FoundationPose):\n")
    w("| keyframe | frame | time (s) | relative to | palm position | finger heading (deg) |")
    w("|---|---|---|---|---|---|")
    for k, v in kf.items():
        w(f"| {k} | {v['frame']} | {v['time_s']} | {v['relative_to']} | {mm(W[k][:3, 3])} | {heading(W[k]):.0f} |")

    w("\n## 2. The skill (what the robot keeps)\n")
    w(f"- palm tilt at the grasp: pitch {g['pitch_deg']} deg, roll {g['roll_deg']} deg")
    w(f"- finger direction: {g['yaw_to_face_deg']} deg from the nearest cube face")
    w(f"- approach direction (hand heading frame, x = fingers): {g['approach_dir']}")
    w(f"- lift: {1e3 * skill['lift']['height_m']:.0f} mm; cube released at {mm(skill['place']['cube_in_tray_m'])}"
      " in the tray frame\n")

    w("## 3. This run's layout (tracked before the arm moved)\n")
    w(f"- cube: {mm(cube[:3, 3])}, yaw {np.degrees(np.arctan2(cube[1, 0], cube[0, 0])):.0f} deg")
    w(f"- tray: {mm(box[:3, 3])}, yaw {np.degrees(np.arctan2(box[1, 0], box[0, 0])):.0f} deg\n")

    w("## 4. The demonstration on this layout\n")
    w(f"Each palm keyframe composed with the run's cube / tray pose (demo turned"
      f" {round(np.degrees(np.arctan2(turn[1, 0], turn[0, 0])))} deg about the cube to the face the robot chose):\n")
    w("| keyframe | human palm, base frame | finger heading (deg) |")
    w("|---|---|---|")
    for k in kf:
        w(f"| {k} | {mm(on[k][:3, 3])} | {heading(on[k]):.0f} |")

    w("\n## 5. The robot's plan against the demonstration\n")
    w(f"- finger heading: robot {plan['finger_yaw_deg']:.0f} deg, human at the grasp {heading(on['grasp']):.0f} deg")
    w(f"- palm tilt used: {tilt:.0%} of the demo's (pitch {tilt * g['pitch_deg']:.1f}, roll {tilt * g['roll_deg']:.1f}"
      " deg); less than 100 % = reduced to keep the fingers off the table or tray")
    w(f"- approach direction (base frame): human {np.round(unit(demo_app), 2).tolist()}, robot"
      f" {np.round(unit(robot_app), 2).tolist()}: {angle(demo_app, robot_app):.0f} deg apart"
      f" (the robot makes it at least {s['min_approach_deg']:.0f} deg steep)")
    w(f"- lift: human {1e3 * skill['lift']['height_m']:.0f} mm, robot {1e3 * (way['lift'][2] - way['grasp'][2]):.0f} mm"
      " (raised if needed to clear the tray's rim)")
    w(f"- release: the cube's centre at {mm(drop)} (demo's place in this tray); robot place raised"
      f" {plan['place_raised_mm']} mm to clear the tray, cube dropped from {plan['cube_drop_mm']} mm\n")
    w("Flange waypoints (base frame) the robot followed, each a straight line:\n")
    w("| waypoint | flange position |")
    w("|---|---|")
    for n, p in way.items():
        w(f"| {n} | {mm(p)} |")

    w("\n## 6. What the arm did\n")
    w(f"- outcome: {run['outcome']}{' (' + run['why'] + ')' if run.get('why') else ''}, {run['duration_s']} s,"
      f" {run['retries']} retries")
    for c in run.get("aims") or []:
        w("- " + ", ".join(f"{k} {v}" for k, v in c.items()))
    w("")
    text = "\n".join(L)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(text)
        print(f"written to {a.out}")
    else:
        print(text)


if __name__ == "__main__":
    main()
