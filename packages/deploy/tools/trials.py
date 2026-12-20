"""Trial records: the robot logs every run (.cache/scripted_runs.jsonl), you add what you saw, this makes the table.

    cd packages/deploy
    python tools/trials.py nominal                  # the last successful run's waypoints -> config/fixed_waypoints.yaml
    python tools/trials.py nominal --last           # the last run's, judged a success by eye (its check missed the cube)
    python tools/trials.py label --layout 1 --success            # judge the last run: cube fully in the tray for 3 s
    python tools/trials.py label --layout 1 --fail "slipped out while lifting" [--intervention]
    python tools/trials.py label --layout 1 --fail "..." --exploratory     # a practice run: kept, not counted
    python tools/trials.py table                    # results/trials.csv as Markdown, with the counts per method

Label every run right after it, failed ones too. A run counts as a success only if it was judged one, needed no
intervention and took at most 90 s (the log's time, from Start to the end of its check, verify_s).
Needs only Python + pyyaml.
"""
import argparse
import csv
import json
from pathlib import Path

import yaml

DEPLOY = Path(__file__).resolve().parents[1]
RUNS = DEPLOY / ".cache" / "scripted_runs.jsonl"
CSV = DEPLOY / "results" / "trials.csv"
FIELDS = ["time", "method", "layout", "success", "duration_s", "intervention", "reason", "counted", "retries",
          "robot_outcome", "phase"]
LIMIT_S = 90.0


def runs():
    if not RUNS.exists():
        raise SystemExit(f"no runs yet ({RUNS})")
    return [json.loads(x) for x in RUNS.read_text().splitlines() if x.strip()]


def rows():
    if not CSV.exists():
        return []
    with open(CSV, newline="") as f:
        return list(csv.DictReader(f))


def nominal(a):
    ok = ("cube in the tray", "cube not seen in the tray") if a.last else ("cube in the tray",)
    good = [r for r in runs() if r["method"] == "aria" and r["outcome"] in ok and r["plan"]]
    if a.last and good and good[-1] is not runs()[-1] and good[-1]["time"] != runs()[-1]["time"]:
        raise SystemExit(f"the last run ({runs()[-1]['time']}) ended with: {runs()[-1]['outcome']}: not usable")
    if not good:
        raise SystemExit("no successful run with the Aria method yet: do the nominal run first")
    r = good[-1]
    if r["retries"]:
        raise SystemExit(f"the run of {r['time']} needed {r['retries']} retries: do a clean nominal run first")
    out = DEPLOY / "config" / "fixed_waypoints.yaml"
    out.write_text(f"# Flange waypoints [x, y, z, qx, qy, qz, qw] (base frame) of the run of {r['time']}, for the fixed-waypoint\n"
                   "# comparison (config/station_fixed.yaml). Written by tools/trials.py nominal.\n"
                   + yaml.safe_dump(r["plan"]["waypoints"], default_flow_style=None, sort_keys=False, width=110))
    print(f"run of {r['time']} -> {out}")


def label(a):
    r, done = runs()[-1], rows()
    if any(x["time"] == r["time"] for x in done):
        raise SystemExit(f"the last run ({r['time']}) is labelled already: edit {CSV} to change it")
    ok, why = a.success, a.fail or ""
    if ok and a.intervention:
        ok, why = False, "intervention"
    if ok and r["duration_s"] > LIMIT_S:
        ok, why = False, f"took longer than {LIMIT_S:.0f} s"
    if ok and r["outcome"] in ("failed", "stopped"):
        raise SystemExit(f"the last run ({r['time']}) ended with: {r['outcome']} ({r['why']}): label it with --fail")
    CSV.parent.mkdir(exist_ok=True)
    new = not CSV.exists()
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        w.writerow({"time": r["time"], "method": r["method"], "layout": a.layout, "success": "yes" if ok else "no",
                    "duration_s": r["duration_s"], "intervention": "yes" if a.intervention else "no",
                    "reason": why or ("" if ok else r["why"] or ""), "counted": "no" if a.exploratory else "yes",
                    "retries": r["retries"], "robot_outcome": r["outcome"], "phase": r["phase"]})
    print(f"{r['time']} {r['method']} layout {a.layout}: {'success' if ok else 'failed'} ({r['duration_s']} s) {why}")


def table(_):
    R = rows()
    if not R:
        raise SystemExit("nothing labelled yet")
    show = ["time", "method", "layout", "success", "duration_s", "retries", "intervention", "reason"]
    for title, sel in (("Counted trials", "yes"), ("Exploratory runs (not counted)", "no")):
        S = [r for r in R if r["counted"] == sel]
        if not S:
            continue
        print(f"\n## {title}\n\n| " + " | ".join(show) + " |\n|" + "---|" * len(show))
        for r in S:
            print("| " + " | ".join(str(r[k]).replace("|", "/") for k in show) + " |")
    print("\n## Summary\n\n| method | successes | on the first try | mean time of successes (s) |\n|---|---|---|---|")
    for m in ("aria", "fixed"):
        S = [r for r in R if r["counted"] == "yes" and r["method"] == m]
        ok = [r for r in S if r["success"] == "yes"]
        first = sum(r["retries"] == "0" for r in ok)
        mean = f"{sum(float(r['duration_s']) for r in ok) / len(ok):.0f}" if ok else "-"
        print(f"| {m} | {len(ok)} / {len(S)} | {first} / {len(S)} | {mean} |")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    n = sub.add_parser("nominal")
    n.add_argument("--last", action="store_true", help="use the last run, judged a success by eye")
    n.set_defaults(run=nominal)
    sub.add_parser("table").set_defaults(run=table)
    p = sub.add_parser("label")
    p.set_defaults(run=label)
    p.add_argument("--layout", required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--success", action="store_true")
    g.add_argument("--fail", metavar="REASON")
    p.add_argument("--intervention", action="store_true")
    p.add_argument("--exploratory", action="store_true")
    a = ap.parse_args()
    a.run(a)


if __name__ == "__main__":
    main()
