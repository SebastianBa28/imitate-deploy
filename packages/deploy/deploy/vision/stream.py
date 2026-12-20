"""Live object points: segment once, track every camera's queries frame by frame, lift with depth, fuse.

ROS-free and torch-free: the segmenter and the per-camera point trackers are injected (deploy/vision/segment.py
and cotracker_stream.py in the vision env; fakes in tests).

    segmenter.segment(rgb, prompts) -> [mask (H,W) bool or None per prompt]
    make_tracker(cam_name) -> tracker with .start(rgb, uv (M,2)) and .push(rgb) -> (uv (M,2), vis (M,) bool)

Each camera is updated on its own (update()), at the rate frames arrive; output() fuses the latest estimate of
every camera that is recent enough. Positions are in the robot base frame (contract.ARM_FRAME), NaN = invalid.
"""
from dataclasses import dataclass

import numpy as np

from deploy.vision.fusion import fuse
from deploy.vision.lift import lift_points
from deploy.vision.queries import init_queries, object_ids


@dataclass
class TrackerOutput:
    xyz: np.ndarray        # (N,3) robot base frame, NaN = invalid
    obj_id: np.ndarray     # (N,)
    t: float               # capture time of the newest camera frame used
    stats: dict


class StreamingObjectTracker:
    def __init__(self, cams, segmenter, make_tracker, prompts, n_points, cross_camera=True, depth_tol_m=0.008,
                 depth_tol_rel=0.01, mask_dilate_px=3, lift_radius=4, gate_m=0.02, max_dt_s=0.1, seed=0):
        self.cams = cams                      # {name: CameraModel}, ordered
        self.segmenter, self.make_tracker = segmenter, make_tracker
        self.prompts, self.n_points = list(prompts), [int(n) for n in n_points]
        if len(self.prompts) != len(self.n_points):
            raise ValueError("vision.prompts and vision.n_points must have the same length")
        self.cross_camera, self.depth_tol_m, self.depth_tol_rel = cross_camera, depth_tol_m, depth_tol_rel
        self.mask_dilate_px, self.lift_radius = mask_dilate_px, lift_radius
        self.gate_m, self.max_dt_s, self.seed = gate_m, max_dt_s, seed
        self.obj_id = object_ids(self.n_points)
        self.table = None
        self.trackers = {}
        self.latest = {}                      # cam -> (slot, P_base, z, t, vis_frac)
        self.masks = {}

    @property
    def n(self):
        return len(self.obj_id)

    @property
    def tracking(self):
        return self.table is not None

    def init(self, frames):
        """frames: {cam: (rgb (H,W,3) uint8, depth_mm (H,W) uint16)} taken at (nearly) the same instant, every
        camera of self.cams. Segments, samples the queries and starts the trackers on these frames. Returns the
        init report (mask pixels, sampled and cross-camera queries per object and camera)."""
        self.stop()
        self.masks = {c: self.segmenter.segment(frames[c][0], self.prompts) for c in self.cams}
        rng = np.random.default_rng(self.seed)
        table = init_queries(self.cams, {c: frames[c][1] for c in self.cams}, self.masks, self.n_points, rng,
                             self.cross_camera, self.depth_tol_m, self.depth_tol_rel, self.mask_dilate_px,
                             self.lift_radius)
        if table.report["filled"] == 0:
            raise RuntimeError("no object found in any camera (segmentation empty or no depth on the objects)")
        for c in self.cams:
            if len(table.uv[c]):
                tr = self.make_tracker(c)
                tr.start(frames[c][0], table.uv[c])
                self.trackers[c] = tr
        self.table = table
        return table.report

    def stop(self):
        self.table, self.trackers, self.latest = None, {}, {}

    def update(self, cam, rgb, depth_mm, t):
        """One new frame of camera `cam` (capture time t, s). Tracks, lifts, stores the camera's estimate."""
        if self.table is None or cam not in self.trackers:
            return
        res = self.trackers[cam].push(rgb)
        if res is None:
            return
        uv, vis = res
        buf = self.cams[cam].depth_to_points(depth_mm)
        P_cam = lift_points(buf, uv, vis, self.lift_radius)
        self.latest[cam] = (self.table.slot[cam], self.cams[cam].to_base(P_cam), P_cam[:, 2], float(t),
                            float(np.mean(vis)) if len(vis) else 0.0)

    def output(self):
        """Fused TrackerOutput from each camera's latest estimate within max_dt_s of the newest; None if no
        camera has an estimate yet."""
        if self.table is None or not self.latest:
            return None
        t_new = max(e[3] for e in self.latest.values())
        ests = []
        for c in self.table.cams:
            e = self.latest.get(c)
            ests.append(None if e is None or t_new - e[3] > self.max_dt_s else e[:3])
        xyz, st = fuse(self.n, ests, self.table.primary, self.gate_m)
        valid = np.isfinite(xyz).all(1)
        stats = {"valid": {p: int(valid[self.obj_id == k].sum()) for k, p in enumerate(self.prompts)},
                 "two_view": int((st["n_views"] >= 2).sum()),
                 "disagree": st["disagree"],
                 "vis": {c: round(self.latest[c][4], 3) for c in self.latest},
                 "used": [c for c, e in zip(self.table.cams, ests) if e is not None]}
        return TrackerOutput(xyz=xyz, obj_id=self.obj_id, t=t_new, stats=stats)
