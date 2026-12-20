"""Grasp timing on a recorded run: did the hand close where the policy meant it to, or early because the arm lagged?

Input: an .npz from the station recorder (arrays `debug`, `metrics`, `cmd`, `meas`, `states`; `debug` = rows
(receive time, /policy/debug JSON) with PointTrackPolicy's palm_now, target_center, obj_centers, chunk, grasp_plan,
grasp_on, grip). Numpy only, offline:

    cd packages/deploy
    pixi run --as-is -e hw python tools/grasp_timing.py /path/run.npz [--cube 0] [--close-above 0.6]

Per grasp onset (grasp_on 0 -> 1 while running) it prints:
    measured   palm centroid (wrist + knuckles) -> cube centre, total and horizontal (xy), and palm height above it
    target     this tick's target centroid -> cube centre (where the policy's timeline says the palm is)
    plan       in the newest raw plan: the planned palm -> cube distance at the first step whose grasp probability
               reaches close_above (where the model itself means to close), and that step's index
    track      |target - measured| at onset
and over the whole run: the command -> arm lag (best time shift) and the residual error.
Reference: the demos start closing at a palm centroid ~8.3 cm from the cube centre.
"""
import argparse
import json

import numpy as np


def load(path):
    d = np.load(path, allow_pickle=True)
    rows = [(t, json.loads(s)) for t, s in d["debug"]]
    rows = [(t, x) for t, x in rows if x.get("status") == "running" and "palm_now" in x]
    return d, rows


def lag(cmd, meas):
    """Best shift (s) of the measured flange onto the command and the RMS error (mm) there and at 0."""
    run = cmd[cmd[:, 9] == 1] if cmd.shape[1] > 9 else cmd
    if len(run) < 20 or len(meas) < 20:
        return None
    tm, Pm, tc, Pc = meas[:, 0], meas[:, 2:5], run[:, 0], run[:, 2:5]
    ok = (tc > tm[0] + 1.6) & (tc < tm[-1] - 1.6)
    if ok.sum() < 10:
        return None
    at = lambda t: np.stack([np.interp(t, tm, Pm[:, i]) for i in range(3)], 1)
    shifts = np.arange(0, 1.5, 0.01)
    err = [np.sqrt(np.mean(np.sum((Pc[ok] - at(tc[ok] + s)) ** 2, 1))) * 1e3 for s in shifts]
    i = int(np.argmin(err))
    return shifts[i], err[i], err[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("npz")
    ap.add_argument("--cube", type=int, default=0, help="object index of the cube (policy.carry.cube_index)")
    ap.add_argument("--close-above", type=float, default=0.6, help="policy.grasp.close_above")
    a = ap.parse_args()
    d, rows = load(a.npz)
    if not rows:
        raise SystemExit("no running ticks with the grasp timing debug fields (palm_now): run with the new policy code")
    t0 = rows[0][0]
    print(f"{len(rows)} running ticks over {rows[-1][0] - t0:.1f} s")
    states = [json.loads(s) for _, s in d["states"]] if "states" in d.files else []
    if states:
        print("params:", states[-1].get("params"))

    on_prev, n = 0.0, 0
    for i, (t, x) in enumerate(rows):
        on = float(x.get("grasp_on", 0.0))
        if on >= 0.5 and on_prev < 0.5:
            n += 1
            cube = np.asarray(x["obj_centers"])[a.cube]
            palm, tgt = np.asarray(x["palm_now"]), np.asarray(x["target_center"])
            dm, dt_ = palm - cube, tgt - cube
            print(f"\ngrasp onset {n} at {t - t0:.1f} s (tick {i})")
            print(f"  measured palm -> cube: {np.linalg.norm(dm) * 100:5.1f} cm (xy {np.linalg.norm(dm[:2]) * 100:5.1f} cm,"
                  f" height {dm[2] * 100:+5.1f} cm)")
            print(f"  target   palm -> cube: {np.linalg.norm(dt_) * 100:5.1f} cm (xy {np.linalg.norm(dt_[:2]) * 100:5.1f} cm,"
                  f" height {dt_[2] * 100:+5.1f} cm)")
            print(f"  tracking |target - measured|: {np.linalg.norm(tgt - palm) * 100:5.1f} cm")
            # the newest raw plan before (or at) this tick, and where the model itself means to close
            for _, y in reversed(rows[:i + 1]):
                gp = y.get("grasp_plan")
                if gp is not None and y.get("chunk") is not None:
                    gp, ch = np.asarray(gp), np.asarray(y["chunk"])
                    k = np.nonzero(gp >= a.close_above)[0]
                    if len(k):
                        dp = ch[k[0]].mean(0) - cube
                        print(f"  plan: closes at step {k[0] + 1} of {len(gp)}, planned palm -> cube "
                              f"{np.linalg.norm(dp) * 100:5.1f} cm (xy {np.linalg.norm(dp[:2]) * 100:5.1f} cm)")
                    else:
                        print(f"  plan: no step reaches {a.close_above} (max {gp.max():.2f})")
                    break
        on_prev = on
    if n == 0:
        print("no grasp onset while running")

    r = lag(d["cmd"], d["meas"]) if len(d["cmd"]) and len(d["meas"]) else None
    if r:
        print(f"\narm: best lag {r[0] * 1e3:.0f} ms (rms {r[1]:.1f} mm; {r[2]:.1f} mm at 0 lag)")
    track = [np.linalg.norm(np.asarray(x["target_center"]) - np.asarray(x["palm_now"])) for _, x in rows]
    print(f"target - measured palm over the run: median {np.median(track) * 100:.1f} cm, "
          f"p90 {np.percentile(track, 90) * 100:.1f} cm")
    print("reference: the demos close at ~8.3 cm palm -> cube")


if __name__ == "__main__":
    main()
