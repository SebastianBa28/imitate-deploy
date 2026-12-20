"""Object point slots and their tracking queries in every camera (no ROS, no torch).

Slots follow the training data's layout (dataset_io.place_points on the aina branch): object k owns
n_points[k] consecutive slots (cube 0-199, tray 200-499 for the default prompts); a slot never changes object or
physical point. At init, each camera that segmented object k samples its share of the object's slots inside its
mask (pixels with valid depth): that camera is the slot's primary. With cross_camera, the slot's 3D point is
projected into every other camera and queried there too when it is visible: inside image, inside that camera's
(dilated) mask of the same object, and that camera's depth agrees with the projected depth (not occluded).
A slot tracked in two cameras gets a fused 3D position from both (fusion.py).
"""
from dataclasses import dataclass, field

import cv2
import numpy as np

from deploy.vision.lift import lift_points


@dataclass
class QueryTable:
    obj_id: np.ndarray                 # (N,) object per slot
    primary: np.ndarray                # (N,) index into cams of the camera that sampled the slot, -1 = empty slot
    P0: np.ndarray                     # (N,3) base-frame position at init, NaN for empty slots
    cams: list                         # camera names, in order
    uv: dict = field(default_factory=dict)     # cam -> (M,2) query pixels on its init frame
    slot: dict = field(default_factory=dict)   # cam -> (M,) slot of each query
    report: dict = field(default_factory=dict)

    @property
    def n(self):
        return len(self.obj_id)


def object_ids(n_points):
    return np.concatenate([np.full(int(n), k, dtype=np.int32) for k, n in enumerate(n_points)])


def _shares(n, k):
    """n slots split over k cameras, remainder to the first ones."""
    return [n // k + (1 if i < n % k else 0) for i in range(k)]


def init_queries(cams, frames, masks, n_points, rng, cross_camera=True, depth_tol_m=0.008, depth_tol_rel=0.01,
                 mask_dilate_px=3, lift_radius=4):
    """cams: {name: CameraModel} (ordered). frames: {name: depth_mm (H,W) uint16} at the init instant.
    masks: {name: [mask (H,W) bool or None per object]}. n_points: slots per object. rng: np.random.Generator.
    Returns a QueryTable."""
    names = list(cams)
    obj_id = object_ids(n_points)
    N = len(obj_id)
    primary = np.full(N, -1, dtype=np.int32)
    P0 = np.full((N, 3), np.nan)
    uv = {c: [] for c in names}
    slot = {c: [] for c in names}
    bufs = {c: cams[c].depth_to_points(frames[c]) for c in names}
    kernel = np.ones((2 * mask_dilate_px + 1,) * 2, np.uint8) if mask_dilate_px > 0 else None
    dil = {}
    for c in names:
        dil[c] = [None if m is None else (cv2.dilate(m.astype(np.uint8), kernel) > 0 if kernel is not None else m)
                  for m in masks[c]]
    report = {"objects": []}
    start = 0
    for k, n_k in enumerate(n_points):
        n_k = int(n_k)
        valid_px = {}
        for c in names:
            m = masks[c][k] if k < len(masks[c]) else None
            if m is not None:
                ys, xs = np.nonzero(m & np.isfinite(bufs[c][..., 2]))
                if len(xs):
                    valid_px[c] = (xs, ys)
        rep = {"slots": n_k, "per_camera": {c: {"mask_px": int(masks[c][k].sum()) if k < len(masks[c]) and
                                                 masks[c][k] is not None else 0, "sampled": 0, "cross": 0}
                                             for c in names}}
        users = [c for c in names if c in valid_px]
        if not users:
            report["objects"].append(rep)
            start += n_k
            continue
        s = start
        for c, share in zip(users, _shares(n_k, len(users))):
            xs, ys = valid_px[c]
            sel = rng.choice(len(xs), size=min(share, len(xs)), replace=False)
            q = np.stack([xs[sel], ys[sel]], 1).astype(np.float64)
            P_cam = lift_points(bufs[c], q, np.ones(len(q), bool), lift_radius)
            ok = np.isfinite(P_cam).all(1)
            q, P_base = q[ok], cams[c].to_base(P_cam[ok])
            idx = np.arange(s, s + len(q))
            primary[idx], P0[idx] = names.index(c), P_base
            uv[c].append(q)
            slot[c].append(idx)
            rep["per_camera"][c]["sampled"] = int(len(q))
            if cross_camera:
                for d in names:
                    if d == c or dil[d][k] is None:
                        continue
                    P_d = cams[d].from_base(P_base)
                    uv_d = cams[d].project(P_d)
                    ok_d = cams[d].in_image(uv_d)
                    if not ok_d.any():
                        continue
                    ui = np.round(uv_d[ok_d]).astype(int)
                    inside = dil[d][k][ui[:, 1], ui[:, 0]]
                    # the point as camera d would lift it must be the same point (catches occlusion, and
                    # silhouette/grazing pixels where d's lift window mixes surfaces)
                    P_meas = lift_points(bufs[d], uv_d[ok_d], inside, lift_radius)
                    gap = np.linalg.norm(P_meas - P_d[ok_d], axis=1)
                    z_proj = P_d[ok_d, 2]
                    agree = inside & np.isfinite(gap) & (gap < depth_tol_m + depth_tol_rel * z_proj)
                    pick = np.nonzero(ok_d)[0][agree]
                    uv[d].append(uv_d[pick])
                    slot[d].append(idx[pick])
                    rep["per_camera"][d]["cross"] += int(len(pick))
            s += share
        report["objects"].append(rep)
        start += n_k
    uv = {c: np.concatenate(v) if v else np.zeros((0, 2)) for c, v in uv.items()}
    slot = {c: np.concatenate(v).astype(np.int64) if v else np.zeros(0, np.int64) for c, v in slot.items()}
    report["filled"] = int((primary >= 0).sum())
    views = np.bincount(np.concatenate(list(slot.values())), minlength=N) if N else np.zeros(0, int)
    report["two_view"] = int((views >= 2).sum())
    return QueryTable(obj_id=obj_id, primary=primary, P0=P0, cams=names, uv=uv, slot=slot, report=report)
