"""Object points from FoundationPose: segment once, register each object's mesh, track its 6D pose every frame in
every camera, fuse the poses in the robot base frame and move the object's fixed slots with it.

ROS-free (deploy/nodes/fp_tracker_node.py drives it). Ported from the foundationpose branch's tools/fp_scene.py and
tools/fp_live.py (af448ae). Needs the pixi `pose` env (FoundationPose's CUDA extensions, `pixi run -e pose build-fp`)
and FoundationPose itself at $FP_ROOT (<repo>/third_party/FoundationPose, weights in its weights/).

- init(frames): Grounding DINO + SAM 2 (deploy/vision/segment.py) find each object (vision.prompts) in the first
  camera that sees it; FoundationPose registers the object's mesh (vision.fp.objects -> config/meshes/<name>.obj)
  there. Symmetric objects (an untextured cube: 24 orientations, the tray: 2) are turned so the mesh's z axis points
  up (canonical_pose), so the slots stay on the same faces from one registration to the next. Every camera's
  tracker starts from that pose, carried through the calibration.
- update(frames): each camera tracks each object (one estimator per object, its tracking state `pose_last` swapped
  per camera). fit = the share of the object rendered at the pose that the camera's depth confirms (within
  fit_tol_m); cameras with fit >= fit_min that agree are averaged (weighted by fit), otherwise the best camera wins;
  cameras not used restart from the fused pose.
- output(): the slots (config/meshes/<name>_points.npy, mesh frame, from tools/sample_mesh_points.py) moved by the
  fused pose, in the robot base frame; obj_id = the prompt index. Every slot gets a position, the far side of the
  object too. NaN for an object that isn't registered, or (drop_weak) whose best fit is below fit_min.

Segmenter models live on the CPU and visit the GPU only to segment: with them resident, registration (~5 GB at
960x720) runs out of memory on the 8 GB GPU. FoundationPose uses a pinhole K (lens distortion ignored, as in fp_live).
"""
import itertools
import os
import sys
import time
from pathlib import Path

import numpy as np

from deploy import config as cfg
from deploy.vision.camera_model import correct_depth
from deploy.vision.stream import TrackerOutput

FP_ROOT = Path(os.environ.get("FP_ROOT", cfg.DEPLOY_ROOT.parents[1] / "third_party" / "FoundationPose")).resolve()

_FP = []


def import_fp():
    """FoundationPose's estimater and Utils modules (imported once; its paths are relative to its own files)."""
    if not _FP:
        if not (FP_ROOT / "estimater.py").exists():
            raise FileNotFoundError(f"FoundationPose not found at {FP_ROOT} (set FP_ROOT, or clone NVlabs/FoundationPose "
                                    "to <repo>/third_party/FoundationPose and run `pixi run -e pose build-fp`)")
        sys.path.insert(0, str(FP_ROOT))
        import estimater
        import Utils
        estimater.set_seed(0)
        _FP.extend([estimater, Utils])
    return _FP[0], _FP[1]


# --- pose helpers (numpy) ------------------------------------------------------------------------------------
def rot_deg(A, B):
    c = (np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def pose_diff(A, B):
    """Translation (mm) and rotation (deg) between two 4x4 poses."""
    return float(1e3 * np.linalg.norm(A[:3, 3] - B[:3, 3])), rot_deg(A, B)


def average_poses(poses, weights):
    """Weighted mean of 4x4 poses: translations averaged, rotations by the weighted quaternion mean."""
    from scipy.spatial.transform import Rotation
    w = np.asarray(weights, np.float64)
    w = w / w.sum()
    out = np.eye(4)
    out[:3, 3] = np.einsum("i,ij->j", w, np.stack([P[:3, 3] for P in poses]))
    out[:3, :3] = Rotation.from_matrix(np.stack([P[:3, :3] for P in poses])).mean(weights=w).as_matrix()
    return out


def fuse(P_base, fit, fit_min, agree_mm, agree_deg, prev=(), switch_margin=0.0):
    """P_base, fit: {camera: 4x4 object pose in the base frame / fit 0..1}; prev: the cameras used last time.
    -> (fused 4x4, cameras used, state: 'fused' | 'single' | 'best' | 'weak').
    When one camera wins (no two good ones agree), the last one used keeps winning unless another's fit is
    switch_margin higher: with cameras that disagree (calibration) and fits that flicker (the shiny bowl, both below
    fit_min), the pose jumped 2-6 cm between them every few frames (2026-12-13)."""
    cams = sorted(P_base, key=lambda c: -fit[c])
    if len(prev) == 1 and prev[0] in fit and fit[cams[0]] - fit[prev[0]] < switch_margin:
        cams.remove(prev[0])
        cams.insert(0, prev[0])
    best = cams[0]
    good = [c for c in cams if fit[c] >= fit_min]
    if good and best not in good:                          # the sticky one fell below fit_min: the best good one
        best = good[0]
    if not good:
        return P_base[best], [best], "weak"
    agree = [c for c in good if all(a <= b for a, b in zip(pose_diff(P_base[c], P_base[best]), (agree_mm, agree_deg)))]
    if len(agree) == 1:
        return P_base[best], [best], "single" if len(good) == 1 else "best"
    return average_poses([P_base[c] for c in agree], [fit[c] for c in agree]), agree, "fused"


def symmetries(mesh, tol=None, n=20000, seed=0):
    """The rotations that map the mesh onto itself, among the 24 rotations of a cube (90 deg steps), about the
    centre of its bounding box, as 4x4 transforms in the mesh frame (identity first). A dense surface sample,
    rotated, must land on the original sample (99 % within `tol`, default 3x the sample spacing)."""
    import trimesh
    from scipy.spatial import cKDTree
    c = mesh.bounds.mean(axis=0)
    P, _ = trimesh.sample.sample_surface(mesh, n, seed=seed)
    tree = cKDTree(P)
    if tol is None:
        tol = 3 * float(np.median(tree.query(P, k=2)[0][:, 1]))
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            R = np.zeros((3, 3))
            R[range(3), perm] = signs
            if np.linalg.det(R) < 0:
                continue
            S = np.eye(4)
            S[:3, :3], S[:3, 3] = R, c - R @ c
            if np.percentile(tree.query(P @ R.T + S[:3, 3])[0], 99) < tol:
                out.append(S)
    out.sort(key=lambda S: -np.trace(S[:3, :3]))            # identity first
    return out


def canonical_pose(P_base, syms, prev=None, up_tol=0.05):
    """The symmetric version of a mesh pose (4x4, robot base frame) to keep after a registration: the mesh's z axis
    as close to straight up as any version allows, and among those (within up_tol of the best) the one closest in
    rotation to `prev` (the pose before a re-registration), else to P_base itself."""
    cands = [P_base @ S for S in syms]
    up = np.array([C[2, 2] for C in cands])                  # mesh z axis . base z
    near = [C for C, u in zip(cands, up) if u >= up.max() - up_tol]
    ref = prev if prev is not None else P_base
    return min(near, key=lambda C: rot_deg(ref, C))


# --- tracker ---------------------------------------------------------------------------------------------------
class FoundationPoseTracker:
    def __init__(self, cams, segmenter, prompts, objects, n_points, mesh_dir="config/meshes", reg_iter=5, track_iter=2,
                 fit_tol_m=0.015, fit_min=0.5, agree_mm=15.0, agree_deg=10.0, drop_weak=False, debug_dir=None, log=print,
                 switch_margin=0.15):
        import torch

        self.torch = torch
        self.cams = cams                                  # {name: CameraModel}, ordered; the first registers first
        self.names = list(cams)
        self.segmenter, self.prompts, self.objects = segmenter, list(prompts), list(objects)
        if not (len(self.prompts) == len(self.objects) == len(n_points)):
            raise ValueError(f"vision.prompts {self.prompts}, vision.fp.objects {self.objects} and vision.n_points "
                             f"{list(n_points)} must have the same length (one per object, in the dataset's order)")
        self.reg_iter, self.track_iter = int(reg_iter), int(track_iter)
        self.fit_tol, self.fit_min, self.agree_mm, self.agree_deg = float(fit_tol_m), float(fit_min), agree_mm, agree_deg
        self.drop_weak = bool(drop_weak)
        self.switch_margin = float(switch_margin)
        self.K = {c: np.asarray(m.K, np.float64) for c, m in cams.items()}
        self.T_base_cam = {c: np.asarray(m.T_base_cam, np.float64) for c, m in cams.items()}
        self.T_cam_base = {c: np.linalg.inv(T) for c, T in self.T_base_cam.items()}
        mesh_dir = cfg.resolve(mesh_dir)

        estimater, self.Utils = import_fp()
        self.debug_dir = str(debug_dir or cfg.DEPLOY_ROOT / ".cache" / "fp_debug")
        self.estimater = estimater
        self.scorer, self.refiner = estimater.ScorePredictor(), estimater.PoseRefinePredictor()   # the networks: kept
        self.glctx = estimater.dr.RasterizeCudaContext()
        self.est = []
        self.set_objects(self.prompts, self.objects, n_points, mesh_dir, log)
        self.gpu = segmenter.device
        self._seg_on("cpu")
        self.stop()

    def set_objects(self, prompts, objects, n_points, mesh_dir="config/meshes", log=print):
        """Track other objects (vision.prompts, vision.fp.objects, vision.n_points of another config): loads their
        meshes and slots, keeps the networks. Tracking stops; send init again."""
        import trimesh
        torch = self.torch
        if not (len(prompts) == len(objects) == len(n_points)):
            raise ValueError(f"vision.prompts {list(prompts)}, vision.fp.objects {list(objects)} and vision.n_points "
                             f"{list(n_points)} must have the same length (one per object, in the dataset's order)")
        mesh_dir = cfg.resolve(mesh_dir)
        points, meshes = [], []
        for name, n in zip(objects, n_points):
            pf, mf = mesh_dir / f"{name}_points.npy", mesh_dir / f"{name}.obj"
            pts = np.load(pf).astype(np.float64)
            if pts.shape != (int(n), 3):
                raise ValueError(f"{pf}: {pts.shape} points, vision.n_points wants {int(n)} "
                                 "(tools/sample_mesh_points.py makes them)")
            points.append(pts)
            meshes.append(trimesh.load(mf, force="mesh"))
        self.stop()
        self.est = []                                 # the old objects' GPU buffers go
        torch.cuda.empty_cache()
        self.prompts, self.objects, self.points = list(prompts), list(objects), points
        self.obj_id = np.concatenate([np.full(len(p), k, np.uint8) for k, p in enumerate(points)])
        self.syms, self.from_c = [], []
        for name, mesh in zip(self.objects, meshes):
            e = self.estimater.FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                              scorer=self.scorer, refiner=self.refiner, glctx=self.glctx, debug=0,
                                              debug_dir=self.debug_dir)
            self.est.append(e)
            self.from_c.append(torch.linalg.inv(e.get_tf_to_centered_mesh()))     # centred mesh -> mesh
            self.syms.append(symmetries(mesh))
            log(f"{name}: {len(mesh.vertices)} vertices, extents {np.round(mesh.extents * 1e3, 1)} mm, "
                f"{len(self.syms[-1])} symmetric orientation(s)")

    # --- state ---
    @property
    def tracking(self):
        return bool(self.pose)

    def stop(self):
        self.pose = {}           # object index -> fused 4x4 mesh pose, base frame
        self.last = {}           # (camera, object index) -> FoundationPose pose_last (torch 4x4, centred mesh, camera)
        self.fit, self.fit_s, self.state, self.used, self.diff = {}, {}, {}, {}, {}
        self.t = None

    def _seg_on(self, device):
        s = self.segmenter
        s.device = self.torch.device(device)
        s.dino.to(s.device)
        if hasattr(s.sam, "to"):
            s.sam.to(s.device)
        if s.device.type == "cpu":
            self.torch.cuda.empty_cache()

    def depth_m(self, cam, depth_mm):
        """uint16 depth (mm, 0 = none) -> float32 metres with the camera's depth correction, 0 = none."""
        z = depth_mm.astype(np.float64) / 1000.0
        ok = z > 0.001
        corr = self.cams[cam].depth_corr
        if corr is not None:
            z[ok] = correct_depth(z[ok], corr)
        z[~ok | ~np.isfinite(z)] = 0.0
        return z.astype(np.float32)

    def _seed(self, cam, k, P_base):
        P_cam = self.T_cam_base[cam] @ P_base
        self.last[(cam, k)] = self.torch.as_tensor(P_cam, dtype=self.torch.float, device="cuda") @ self.from_c[k]

    def _fit(self, cam, k, depth_t):
        """Share of object k rendered at camera cam's tracked pose that cam's depth confirms; 0 if (nearly) out of view."""
        h, w = depth_t.shape
        _, d_r, _ = self.Utils.nvdiffrast_render(K=self.K[cam], H=h, W=w, ob_in_cams=self.last[(cam, k)].reshape(1, 4, 4),
                                                 glctx=self.est[k].glctx, mesh_tensors=self.est[k].mesh_tensors)
        d_r = d_r[0]
        vis = d_r > 0
        nv = int(vis.sum())
        if nv < 50:
            return 0.0
        ok = vis & (depth_t > 0) & ((depth_t - d_r).abs() < self.fit_tol)
        return float(ok.sum()) / nv

    # --- init / update ---
    def init(self, frames):
        """frames: {camera: (rgb uint8 HxWx3, depth uint16 mm)}. Segments + registers every object; raises if none
        is found. -> report dict."""
        prev = dict(self.pose)
        self.stop()
        masks = {}
        t0 = time.perf_counter()
        self._seg_on(self.gpu)
        try:
            for c in self.names:
                todo = [k for k in range(len(self.objects)) if k not in masks]
                if not todo:
                    break
                found = self.segmenter.segment(frames[c][0], [self.prompts[k] for k in todo])
                for k, m in zip(todo, found):
                    if m is not None:
                        masks[k] = (c, m)
        finally:
            self._seg_on("cpu")
        t_seg = time.perf_counter() - t0
        report = {"segment_s": t_seg, "objects": [], "missing": [self.prompts[k] for k in range(len(self.objects))
                                                                   if k not in masks]}
        for k, (c, m) in sorted(masks.items()):
            rgb, depth_mm = frames[c]
            t1 = time.perf_counter()
            P = np.asarray(self.est[k].register(K=self.K[c], rgb=rgb, depth=self.depth_m(c, depth_mm), ob_mask=m,
                                                iteration=self.reg_iter), np.float64).reshape(4, 4)
            self.torch.cuda.empty_cache()
            P_base = self.T_base_cam[c] @ P
            if len(self.syms[k]) > 1:
                P_base = canonical_pose(P_base, self.syms[k], prev.get(k))
            self.pose[k] = P_base
            for c2 in self.names:
                self._seed(c2, k, P_base)
            report["objects"].append({"prompt": self.prompts[k], "object": self.objects[k], "camera": c,
                                      "mask_px": int(m.sum()), "register_s": time.perf_counter() - t1,
                                      "position": [round(float(x), 4) for x in P_base[:3, 3]]})
        if not self.pose:
            raise RuntimeError(f"no object found ({', '.join(self.prompts)}) in {', '.join(self.names)}")
        return report

    def update(self, frames):
        """frames: {camera: (rgb, depth uint16 mm, t capture time s)}: one tracking step per camera and object.
        -> {camera: compute s}."""
        torch = self.torch
        compute, P_base = {}, {k: {} for k in self.pose}
        for c, (rgb, depth_mm, t) in frames.items():
            t0 = time.perf_counter()
            depth = self.depth_m(c, depth_mm)
            depth_t = torch.as_tensor(depth, device="cuda")
            for k in self.pose:
                e = self.est[k]
                e.pose_last = self.last[(c, k)]
                P = np.asarray(e.track_one(rgb=rgb, depth=depth, K=self.K[c], iteration=self.track_iter),
                               np.float64).reshape(4, 4)
                self.last[(c, k)] = e.pose_last
                self.fit[(c, k)] = self._fit(c, k, depth_t)
                P_base[k][c] = self.T_base_cam[c] @ P
            torch.cuda.synchronize()
            compute[c] = time.perf_counter() - t0
            self.t = t if self.t is None else max(self.t, t)
        for k in self.pose:
            for c in P_base[k]:                                   # smoothed for the choice: fits flicker
                old = self.fit_s.get((c, k))
                self.fit_s[(c, k)] = self.fit[(c, k)] if old is None else old + 0.3 * (self.fit[(c, k)] - old)
            fits = {c: self.fit_s[(c, k)] for c in P_base[k]}
            self.pose[k], self.used[k], self.state[k] = fuse(P_base[k], fits, self.fit_min, self.agree_mm, self.agree_deg,
                                                                prev=self.used.get(k, ()), switch_margin=self.switch_margin)
            if len(P_base[k]) > 1:
                a, b = list(P_base[k])[:2]
                self.diff[k] = pose_diff(P_base[k][a], P_base[k][b])
            for c in self.names:
                if c in P_base[k] and c not in self.used[k]:      # restart cameras not used from the fused pose
                    self._seed(c, k, self.pose[k])
        return compute

    def best_fit(self, k):
        return max((f for (c, kk), f in self.fit.items() if kk == k), default=0.0)

    def output(self):
        """TrackerOutput: the slots of every object in the base frame (NaN = not registered / weak), or None
        before the first tracked frame."""
        if not self.pose or self.t is None:
            return None
        xyz = np.full((len(self.obj_id), 3), np.nan, np.float32)
        off = 0
        stats = {"valid": {}, "fit": {}, "state": {}, "used": {}, "two_view": 0, "disagree": 0, "diff": {}}
        for k, pts in enumerate(self.points):
            p = self.prompts[k]
            P = self.pose.get(k)
            fit = self.best_fit(k)
            ok = P is not None and not (self.drop_weak and fit < self.fit_min)
            if ok:
                xyz[off:off + len(pts)] = pts @ P[:3, :3].T + P[:3, 3]
                if self.state.get(k) == "fused":
                    stats["two_view"] += len(pts)
            if k in self.diff and self.state.get(k) == "best":
                stats["disagree"] += len(pts)
            stats["valid"][p] = len(pts) if ok else 0
            stats["fit"][p] = round(fit, 3)
            stats["state"][p] = self.state.get(k, "missing" if P is None else "registered")
            stats["used"][p] = self.used.get(k, [])
            if k in self.diff:                                   # the first two cameras' poses: mm, deg apart
                stats["diff"][p] = [round(float(x), 1) for x in self.diff[k]]
            off += len(pts)
        return TrackerOutput(xyz=xyz, obj_id=self.obj_id, t=self.t, stats=stats)
