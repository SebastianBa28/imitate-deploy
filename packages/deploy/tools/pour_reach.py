"""Offline check of the pour (ScriptedPickPolicy, task: pour; deploy/policies/pour.py): no robot, ROS or GPU.

    cd packages/deploy
    python tools/pour_reach.py                              # many can/bowl layouts
    python tools/pour_reach.py --layout 0.52,0.15,0.27,270  # one: bowl x, y; can distance (m), direction (deg)
Needs numpy, pyyaml, scipy. Config: IMITATE_DEPLOY_CONFIG, default config/station_scripted_pour.yaml.

Each layout runs the real policy in tools/scripted_dryrun.py's simulation (a fake arm that lags and settles off its
command, a fake tracker and hand; the can follows the hand once the fingers close at the grasp point), then follows the
whole commanded flange path with Panda IK (joint limits). Directions: 0 deg = the can further from the robot than the
bowl, 90 = to its left (base frame). Checks the logic, the geometry and the reach, NOT the grasp or the liquid.
"""
import argparse
import itertools
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
os.environ.setdefault("IMITATE_DEPLOY_CONFIG", "config/station_scripted_pour.yaml")
sys.path[:0] = [str(DEPLOY), str(DEPLOY / "tools"), str(DEPLOY.parent)]
import scripted_dryrun as dry  # noqa: E402
from deploy.policies.scripted_pick import ScriptedPickPolicy  # noqa: E402

CONF = dry.CONF


def layout(bx, by, dist, deg):
    table = float(CONF["policy"]["scripted"]["table_z_m"])
    can, bowl = np.eye(4), np.eye(4)
    a = np.deg2rad(deg)
    can[:3, 3] = [bx + dist * np.cos(a), by + dist * np.sin(a), table]
    bowl[:3, 3] = [bx, by, table]
    return can, bowl


def layouts(dist):
    """Bowl on a grid of the region the cube/tray trials used, the can `dist` from it in 12 directions."""
    out = []
    for bx, by in itertools.product((0.42, 0.52, 0.62), (-0.15, 0.0, 0.15)):
        for d in range(0, 360, 30):
            c = np.array([bx + dist * np.cos(np.deg2rad(d)), by + dist * np.sin(np.deg2rad(d))])
            if 0.30 <= c[0] <= 0.72 and abs(c[1]) <= 0.35:
                out.append((bx, by, d))
    return out


def run(args):
    bx, by, dist, d, fail = args
    can, bowl = layout(bx, by, dist, d)
    p = ScriptedPickPolicy(None, CONF)
    p.plan_in_thread = False             # simulated time runs faster than the planning thread
    out, path, end = dry.simulate(p, can, bowl, fail=fail)
    margin = None
    if out.startswith("done: can back"):
        margin, where = dry.reach(path)
        if margin is None:
            out = f"commanded path not followable ({where})"
    return (bx, by, d), out, p.plan if p.plan and p.plan.get("task") == "pour" else None, margin, len(path) / CONF["policy"]["hz"]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dist", type=float, default=0.266, help="can to bowl (m); the demo: 0.266")
    ap.add_argument("--layout", help="bowl_x,bowl_y,dist,direction_deg")
    a = ap.parse_args()
    k = ScriptedPickPolicy(None, CONF).skill
    print(f"skill {k['source']['recording']} ep {k['source']['episode']}, config {os.environ['IMITATE_DEPLOY_CONFIG']}")
    if a.layout:
        bx, by, dist, d = map(float, a.layout.split(","))
        key, out, plan, margin, T = run((bx, by, dist, d, None))
        print(f"{out} ({T:.0f} s)")
        if plan:
            print({x: plan[x] for x in ("d_pour", "d_grasp", "margin_deg", "tightest", "plan_s", "not_used")})
        print(f"joint margin along the commanded path: {margin}")
        return 0 if out.startswith("done: can back") else 1

    L = layouts(a.dist)
    with ProcessPoolExecutor() as ex:
        res = list(ex.map(run, [(bx, by, a.dist, d, None) for bx, by, d in L]))
    ok = [r for r in res if r[1].startswith("done: can back")]
    why, turned, by_dir = Counter(), Counter(), {}
    for key, out, plan, margin, T in res:
        good = out.startswith("done: can back")
        if not good:
            why[out.split(" (")[0]] += 1
            print(f"  bowl {key[:2]} can dir {key[2]:3d}: {out[:160]}")
        elif plan:
            turned[(plan["d_pour"], plan["d_grasp"])] += 1
        s = by_dir.setdefault(key[2], [0, 0])
        s[0] += 1
        s[1] += good
    print(f"\n{len(ok)}/{len(L)} layouts poured and put back"
          + (f"; joint margin along the commanded path at least {min(r[3] for r in ok):.0f} deg; "
             f"{min(r[4] for r in ok):.0f}-{max(r[4] for r in ok):.0f} s (with 8 s of detection); planning "
             f"{max(r[2]['plan_s'] for r in ok if r[2]):.1f} s at most" if ok else ""))
    print("grasp/pour turns used (d_pour, d_grasp: layouts):", dict(turned))
    if why:
        print("not done:", dict(why))
    print("by direction of the can from the bowl: " + ", ".join(f"{d}: {g}/{n}" for d, (n, g) in sorted(by_dir.items())))

    # failures, on the first layout that works
    if ok:
        bx, by, d = ok[0][0]
        for fail, want in (("miss once", "done: can back"), ("always miss", "stopped: check"),
                           ("lost", "stopped: detect"), ("moving", "stopped: locate")):
            _, out, _, _, T = run((bx, by, a.dist, d, fail))
            print(f"{'PASS' if out.startswith(want) else 'FAIL'}  {fail}: {out[:140]} ({T:.0f} s)")
        p = ScriptedPickPolicy(None, CONF)
        p.plan_in_thread = False
        can, bowl = layout(bx, by, a.dist, d)
        out = dry.simulate(p, can, bowl, preview=True)[0]
        print(f"{'PASS' if out == 'done: preview' else 'FAIL'}  preview: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
