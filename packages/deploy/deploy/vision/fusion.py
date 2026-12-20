"""Per-slot fusion of the cameras' 3D estimates (no ROS, no torch).

Each camera tracks its queries (queries.py) and lifts them with its own depth. Per slot: every valid estimate
counts; when they agree (all within gate_m of their mean), the result is their mean weighted by 1/z^2 (stereo
depth error grows with z^2); when they disagree, the slot's primary camera wins (the one that sampled the point,
so the point is surely on that camera's side of the object); one valid estimate is used as it is; none = NaN.
"""
import numpy as np


def fuse(n, estimates, primary, gate_m=0.02):
    """n: slots. estimates: list over cameras (in QueryTable.cams order) of (slot (M,), P_base (M,3), z (M,))
    or None for a camera with no fresh estimate. primary: (n,) camera index per slot (-1 = empty).
    Returns xyz (n,3) NaN = invalid, and stats {"n_views": (n,) int, "disagree": int}."""
    C = len(estimates)
    est = np.full((n, C, 3), np.nan)
    w = np.zeros((n, C))
    for c, e in enumerate(estimates):
        if e is None:
            continue
        s, P, z = e
        ok = np.isfinite(P).all(1) & np.isfinite(z) & (z > 0)
        est[s[ok], c] = P[ok]
        w[s[ok], c] = 1.0 / z[ok] ** 2
    valid = np.isfinite(est).all(2)
    n_views = valid.sum(1)
    wsum = w.sum(1)
    out = np.full((n, 3), np.nan)
    has = n_views > 0
    out[has] = np.nansum(est[has] * w[has, :, None], axis=1) / wsum[has, None]
    disagree = 0
    multi = np.nonzero(n_views >= 2)[0]
    if len(multi):
        d = np.linalg.norm(est[multi] - out[multi, None], axis=2)
        bad = multi[np.nanmax(d, axis=1) > gate_m]
        disagree = len(bad)
        for s_ in bad:
            p = primary[s_]
            if p >= 0 and valid[s_, p]:
                out[s_] = est[s_, p]
    return out, {"n_views": n_views, "disagree": disagree}
