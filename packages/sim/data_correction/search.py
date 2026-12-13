"""The search baseline for repairing failed demo replays (data correction, step 2): small, bounded corrections of the
replayed hand, never of the objects.

Corrections (CORRECTIONS, each applied alone to the original demo):
  shift   the whole recorded hand (and its start) moved by 1 or 2 cm along +-x, +-y, or down / 1 cm up (base frame)
  grasp   the fingers' motion (tips in the palm frame) 2 or 4 frames (0.2 / 0.4 s) earlier or later, the palm unchanged

It runs EVERY correction on every failed demo of a replay_all.py run (the grid; cheap: ~1 s of CPU per replay), then
reads the strategies off that table:
  oracle        any correction works (the ceiling for any proposer with single corrections)
  fixed order   CORRECTIONS tried in their listed order (fixed before seeing any result), at most --tries
The listed order is a guess made before running anything: lower first (most failures touch the cube without lifting
it), then grasp earlier, then horizontal shifts.

    cd packages/deploy
    export IMITATE_DEPLOY_OVERRIDES=config/sim_fp.yaml:config/sim_lab.yaml:config/sim_s2r.yaml:config/sim_s2r_lab.yaml
    pixi run -e sim-policy python ../sim/data_correction/search.py --base ../sim/data_correction/runs/s2r --tries 5
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from replay_all import demos, run_one  # noqa: E402

CORRECTIONS = [  # (name, tips_sim arguments), in the fixed-order baseline's order
    ("z-1", ["--replay-shift", "0", "0", "-0.01"]),
    ("grasp+2", ["--replay-grasp-shift", "2"]),
    ("x+1", ["--replay-shift", "0.01", "0", "0"]),
    ("y+1", ["--replay-shift", "0", "0.01", "0"]),
    ("y-1", ["--replay-shift", "0", "-0.01", "0"]),
    ("x-1", ["--replay-shift", "-0.01", "0", "0"]),
    ("z-2", ["--replay-shift", "0", "0", "-0.02"]),
    ("grasp+4", ["--replay-grasp-shift", "4"]),
    ("grasp-2", ["--replay-grasp-shift", "-2"]),
    ("x+2", ["--replay-shift", "0.02", "0", "0"]),
    ("y+2", ["--replay-shift", "0", "0.02", "0"]),
    ("y-2", ["--replay-shift", "0", "-0.02", "0"]),
    ("x-2", ["--replay-shift", "-0.02", "0", "0"]),
    ("z+1", ["--replay-shift", "0", "0", "0.01"]),
    ("grasp-4", ["--replay-grasp-shift", "-4"]),
]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", type=Path, required=True, help="a replay_all.py output folder (its results.jsonl)")
    ap.add_argument("--out", type=Path, help="default: <base>/search")
    ap.add_argument("--tries", type=int, default=5)
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--extra-s", type=float, default=4.0)
    ap.add_argument("--reach-cm", type=float, default=5.0)
    ap.add_argument("--lift-cm", type=float, default=2.0)
    a = ap.parse_args()

    base = {r["episode"]: r for r in map(json.loads, open(a.base / "results.jsonl"))}
    failed = sorted(ep for ep, r in base.items() if r["outcome"] != "success")
    eps = demos(os.environ.get("IMITATE_DEPLOY_OVERRIDES") or sys.exit("set IMITATE_DEPLOY_OVERRIDES"))
    a.out = (a.out or a.base / "search").resolve()
    (a.out / "logs").mkdir(parents=True, exist_ok=True)

    jobs = [(ep, name, args) for ep in failed for name, args in CORRECTIONS]
    print(f"{len(failed)} failed demos x {len(CORRECTIONS)} corrections = {len(jobs)} replays", flush=True)
    grid = {}
    with ThreadPoolExecutor(a.workers) as pool, open(a.out / "grid.jsonl", "w") as f:
        for (ep, name, _), row in zip(jobs, pool.map(lambda j: run_one(j[0], eps[j[0]], a, j[2], f"ep{j[0]}_{j[1]}"),
                                                     jobs)):
            row["correction"] = name
            grid[ep, name] = row
            f.write(json.dumps(row) + "\n")

    ok = {k: r["outcome"] == "success" for k, r in grid.items()}
    oracle = [ep for ep in failed if any(ok[ep, n] for n, _ in CORRECTIONS)]
    order = [n for n, _ in CORRECTIONS][:a.tries]
    fixed = {}
    for ep in failed:
        fixed[ep] = next((i + 1 for i, n in enumerate(order) if ok[ep, n]), None)
    rec = [ep for ep, t in fixed.items() if t]
    print("\nper correction (failed demos it repairs): " + ", ".join(
        f"{n} {sum(ok[ep, n] for ep in failed)}" for n, _ in CORRECTIONS))
    print(f"oracle (any of {len(CORRECTIONS)}): {len(oracle)}/{len(failed)} repaired")
    print(f"fixed order, <= {a.tries} tries ({', '.join(order)}): {len(rec)}/{len(failed)} repaired, "
          f"tries used {sum(fixed[ep] or a.tries for ep in failed)} ({sum(fixed[ep] for ep in rec) / max(1, len(rec)):.1f}"
          f" per repaired demo)")
    print(f"never repaired: {[ep for ep in failed if ep not in oracle]}")
    summary = {"failed": failed, "corrections": [n for n, _ in CORRECTIONS], "tries": a.tries,
               "oracle": oracle, "fixed_order": order, "fixed_tries": fixed}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(f"wrote {a.out / 'grid.jsonl'}, {a.out / 'summary.json'}")


if __name__ == "__main__":
    main()
