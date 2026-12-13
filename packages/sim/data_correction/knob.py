"""The knob tuner (data correction, step 4): a diagnosis of what went wrong becomes a bounded edit of the replayed hand,
and the replay's result decides the second try. Fixed rules, no learning:

  try 1   one step in the diagnosis' direction (DIRECTIONS: 1.5 cm, or 0.3 s for the fingers)
  try 2   if try 1 got closer to a grasp (progress(): the cube lifted, or the fingertips nearer to it) -> twice that
          step; otherwise one step for the second diagnosis (none or the same: the opposite of the first)

Where the diagnosis comes from is the experiment: a VLM looking at the failed replay (vlm.py --mode diagnose), or no
model at all. For the no-model baselines this runs the whole knob grid per demo (every direction at one and two
steps, 16 replays), so any (first, second) diagnosis pair can be scored without running it again:

  random pairs   the mean over every ordered pair of different directions (the "simple search" of the handout)
  oracle         any of the 16 edits works (the ceiling for this edit space)

    cd packages/deploy
    export IMITATE_DEPLOY_OVERRIDES=config/sim_fp.yaml:config/sim_lab.yaml:config/sim_s2r.yaml:config/sim_s2r_lab.yaml
    pixi run -e sim-policy python ../sim/data_correction/knob.py --base ../sim/data_correction/runs/s2r --first 20
"""
import argparse
import itertools
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_all import demos, run_one  # noqa: E402

# diagnosis -> one step (dx, dy, dz in m, finger timing in frames of 0.1 s; frames > 0 = the fingers close earlier)
DIRECTIONS = {
    "closes_too_early": (0.0, 0.0, 0.0, -3),
    "closes_too_late": (0.0, 0.0, 0.0, 3),
    "hand_too_high": (0.0, 0.0, -0.015, 0),
    "hand_too_low": (0.0, 0.0, 0.01, 0),
    "hand_behind_cube": (0.015, 0.0, 0.0, 0),      # between the robot base and the cube: forward (+x)
    "hand_beyond_cube": (-0.015, 0.0, 0.0, 0),
    "hand_left_of_cube": (0.0, -0.015, 0.0, 0),    # on the robot's left (+y): to the right
    "hand_right_of_cube": (0.0, 0.015, 0.0, 0),
}
LIMITS = (0.03, 0.03, 0.03, 6)                     # |dx|, |dy|, |dz| (m), |finger timing| (frames)


def edit(diag, steps=1, sign=1):
    """The bounded edit for `steps` steps of diag (sign -1: the opposite direction)."""
    v = np.array(DIRECTIONS[diag], dtype=float) * steps * sign
    return tuple(float(np.clip(x, -lim, lim)) for x, lim in zip(v, LIMITS))


def combined(diags, steps=1):
    """One edit fixing several diagnoses at once: the sum of their steps, each axis within LIMITS."""
    v = sum((np.array(DIRECTIONS[d], dtype=float) for d in dict.fromkeys(diags)), np.zeros(4)) * steps
    return tuple(float(np.clip(x, -lim, lim)) for x, lim in zip(v, LIMITS))


def second_combined(diags, before, after):
    """Try 2 for a combined first edit: twice it when it got closer to a grasp, else the most important diagnosis
    alone (a single one: its opposite)."""
    if progress(after) > progress(before) + 0.2:
        return combined(diags, 2)
    return edit(diags[0]) if len(set(diags)) > 1 else edit(diags[0], 1, sign=-1)


def args_for(e):
    dx, dy, dz, g = e
    return ["--replay-shift", f"{dx:.4f}", f"{dy:.4f}", f"{dz:.4f}", "--replay-grasp-shift", str(int(round(g)))]


def name_of(e):
    dx, dy, dz, g = e
    return f"dx{dx * 100:+.1f}_dy{dy * 100:+.1f}_dz{dz * 100:+.1f}_g{int(round(g)):+d}"


def progress(row):
    """How close a replay came to a grasp: a lifted cube beats any approach, then the nearer fingertips."""
    if row.get("outcome") == "success":
        return 1e3
    return 100.0 + row["lift_cm"] if row.get("lift_cm", 0.0) >= 1.0 else -row.get("closest_cm", 99.0)


def second_edit(first_diag, second_diag, before, after):
    """Try 2's edit from try 1's result (rows of the replay before and after try 1)."""
    if progress(after) > progress(before) + 0.2:
        return edit(first_diag, 2)
    if second_diag in DIRECTIONS and second_diag != first_diag:
        return edit(second_diag, 1)
    return edit(first_diag, 1, sign=-1)


def strategy_outcome(grid, base, first, second):
    """(repaired, tries used) of the knob tuner for one demo, read from its grid (no replay)."""
    e1 = edit(first, 1)
    r1 = grid[name_of(e1)]
    if r1["outcome"] == "success":
        return True, 1
    r2 = grid.get(name_of(second_edit(first, second, base, r1)))
    return (r2 is not None and r2["outcome"] == "success"), 2


def grid_edits():
    out = {}
    for d in DIRECTIONS:
        for steps, sign in ((1, 1), (2, 1), (1, -1)):
            e = edit(d, steps, sign)
            out[name_of(e)] = e
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True)
    ap.add_argument("--first", type=int, help="only the first N failed demos (sorted)")
    ap.add_argument("--episodes", type=int, nargs="+")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--extra-s", type=float, default=4.0)
    ap.add_argument("--reach-cm", type=float, default=5.0)
    ap.add_argument("--lift-cm", type=float, default=2.0)
    a = ap.parse_args()

    base = {r["episode"]: r for r in map(json.loads, open(a.base / "results.jsonl"))}
    failed = a.episodes or sorted(ep for ep, r in base.items() if r["outcome"] != "success")[:a.first]
    eps = demos(os.environ.get("IMITATE_DEPLOY_OVERRIDES") or sys.exit("set IMITATE_DEPLOY_OVERRIDES"))
    a.out = (a.base / "knob").resolve()
    (a.out / "logs").mkdir(parents=True, exist_ok=True)
    edits = grid_edits()
    jobs = [(ep, n, e) for ep in failed for n, e in edits.items()]
    print(f"{len(failed)} failed demos x {len(edits)} edits = {len(jobs)} replays", flush=True)
    grid = {ep: {} for ep in failed}
    with ThreadPoolExecutor(a.workers) as pool, open(a.out / "grid.jsonl", "w") as f:
        for (ep, n, _), row in zip(jobs, pool.map(lambda j: run_one(j[0], eps[j[0]], a, args_for(j[2]),
                                                                    f"ep{j[0]}_{j[1]}"), jobs)):
            row["edit"] = n
            grid[ep][n] = row
            f.write(json.dumps(row) + "\n")

    dirs = list(DIRECTIONS)
    pairs = list(itertools.permutations(dirs, 2))
    rand = sum(np.mean([strategy_outcome(grid[ep], base[ep], d1, d2)[0] for d1, d2 in pairs]) for ep in failed)
    oracle = sum(any(r["outcome"] == "success" for r in grid[ep].values()) for ep in failed)
    per_dir = {d: sum(grid[ep][name_of(edit(d))]["outcome"] == "success" for ep in failed) for d in dirs}
    print(f"\nknob tuner without a model, <= 2 tries: random diagnosis pairs {rand:.1f}/{len(failed)} (mean of "
          f"{len(pairs)} pairs); oracle (any of {len(edits)} edits) {oracle}/{len(failed)}")
    print("one step per direction repairs: " + ", ".join(f"{d} {n}" for d, n in per_dir.items()))
    (a.out / "summary.json").write_text(json.dumps({"failed": failed, "random_pairs": rand, "oracle": oracle,
                                                    "per_direction": per_dir}, indent=1))


if __name__ == "__main__":
    main()
