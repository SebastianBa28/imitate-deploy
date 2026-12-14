"""Calibration solvers, ported from the aina branch (packages/data/scene_calib.py, scene_handeye.py) with the file
loading taken out: everything here works on detections already in memory. numpy + OpenCV + scipy, no ROS.

Frames: world = the table frame (the ChArUco board lying flat at the first capture; origin at its top-left
chessboard corner, x along the rows, y towards the board's top edge, z up). base = the robot base frame.
"""
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.sparse import lil_matrix
from scipy.spatial.transform import Rotation


# ----------------------------------------------------------------------------- geometry
def inv(T):
    out = np.eye(4)
    R, t = T[:3, :3], T[:3, 3]
    out[:3, :3] = R.T
    out[:3, 3] = -R.T @ t
    return out


def transform(T, P):
    return P @ T[:3, :3].T + T[:3, 3]


def rt_to_T(rvec, tvec):
    T = np.eye(4)
    T[:3, :3] = cv2.Rodrigues(np.asarray(rvec, np.float64).reshape(3))[0]
    T[:3, 3] = np.asarray(tvec, np.float64).reshape(3)
    return T


def T_to_rt(T):
    return cv2.Rodrigues(T[:3, :3])[0].reshape(3), T[:3, 3].copy()


def pose_to_T(position, quat_xyzw):
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quat_xyzw).as_matrix()
    T[:3, 3] = position
    return T


def rot_deg(T):
    return float(np.degrees(np.linalg.norm(cv2.Rodrigues(T[:3, :3])[0])))


def mean_pose(Ts):
    """Average of rigid transforms: rotation mean (quaternions), median translation."""
    out = np.eye(4)
    out[:3, :3] = Rotation.from_matrix(np.stack([T[:3, :3] for T in Ts])).mean().as_matrix()
    out[:3, 3] = np.median(np.stack([T[:3, 3] for T in Ts]), 0)
    return out


def undistort(uv, K, dist):
    """Pixels -> normalized image coordinates."""
    return cv2.undistortPoints(np.asarray(uv, np.float64).reshape(-1, 1, 2), K, dist).reshape(-1, 2)


def triangulate(P_list, xy_list):
    """DLT from normalized coordinates and 3x4 [R|t] (world -> camera) matrices."""
    A = []
    for P, (x, y) in zip(P_list, xy_list):
        A.append(x * P[2] - P[0])
        A.append(y * P[2] - P[1])
    X = np.linalg.svd(np.asarray(A))[2][-1]
    return X[:3] / X[3]


def pnp(obj, uv, K, dist, flags):
    """(T_cam_obj, rms px) or None."""
    ok, rvec, tvec = cv2.solvePnP(obj, uv, K, dist, flags=flags)
    if not ok:
        return None
    rvec, tvec = cv2.solvePnPRefineLM(obj, uv, K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(obj, rvec, tvec, K, dist)
    return rt_to_T(rvec, tvec), float(np.sqrt(np.mean(np.sum((proj.reshape(-1, 2) - uv) ** 2, 1))))


def correct_depth(z, corr):
    """Same as deploy.vision.camera_model.correct_depth: 1/z_true = a/z_sensor + b."""
    return 1.0 / (corr["a"] / z + corr["b"])


# ----------------------------------------------------------------------------- board (camera -> world)
def make_board(spec):
    d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, spec["dictionary"]))
    return cv2.aruco.CharucoBoard((spec["squares_x"], spec["squares_y"]), spec["square_mm"] / 1000.0,
                                  spec["marker_mm"] / 1000.0, d)


def t_world_board(spec):
    """Board frame (z into the board) -> table frame (z up), board surface spec['z_mm'] above the table."""
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[2, 3] = spec.get("z_mm", 0.0) / 1000.0
    return T


def refine_board(K, dist, obs, T_world_cam0, T_world_board0, flat_keys, obj_all, T_flat):
    """Joint least squares over the corner reprojection error.
    obs: list of (capture key, cam, ids, uv). Optimizes T_world_cam per camera and T_world_board per non-flat
    capture (flat captures fixed at T_flat). K, dist: {cam: ...}. Returns (T_world_cam, T_world_board, rms per cam)."""
    cam_ids = list(T_world_cam0)
    moving = sorted({k for k, *_ in obs if k not in flat_keys})
    ci = {c: i for i, c in enumerate(cam_ids)}
    fi = {k: i for i, k in enumerate(moving)}
    nc = 6 * len(cam_ids)

    def pack():
        x = []
        for c in cam_ids:
            x += list(np.r_[T_to_rt(inv(T_world_cam0[c]))])      # parametrize T_cam_world
        for k in moving:
            x += list(np.r_[T_to_rt(T_world_board0[k])])
        return np.array(x)

    def unpack(x):
        T_cw = {c: rt_to_T(x[6 * i:6 * i + 3], x[6 * i + 3:6 * i + 6]) for c, i in ci.items()}
        T_wb = {k: rt_to_T(x[nc + 6 * j:nc + 6 * j + 3], x[nc + 6 * j + 3:nc + 6 * j + 6]) for k, j in fi.items()}
        return T_cw, T_wb

    def residuals(x):
        T_cw, T_wb = unpack(x)
        res = []
        for k, c, ids, uv in obs:
            rvec, tvec = T_to_rt(T_cw[c] @ T_wb.get(k, T_flat))
            proj, _ = cv2.projectPoints(obj_all[ids], rvec, tvec, K[c], dist[c])
            res.append((proj.reshape(-1, 2) - uv).ravel())
        return np.concatenate(res)

    n_res = sum(2 * len(ids) for _, _, ids, _ in obs)
    sparsity = lil_matrix((n_res, nc + 6 * len(moving)), dtype=int)
    r = 0
    for k, c, ids, _ in obs:
        m = 2 * len(ids)
        sparsity[r:r + m, 6 * ci[c]:6 * ci[c] + 6] = 1
        if k in fi:
            sparsity[r:r + m, nc + 6 * fi[k]:nc + 6 * fi[k] + 6] = 1
        r += m
    sol = least_squares(residuals, pack(), jac_sparsity=sparsity, loss="huber", f_scale=1.5, x_scale="jac",
                        max_nfev=200)
    T_cw, T_wb = unpack(sol.x)
    res = residuals(sol.x).reshape(-1, 2)
    per, r = {c: [] for c in cam_ids}, 0
    for k, c, ids, _ in obs:
        per[c].append(res[r:r + len(ids)])
        r += len(ids)
    rms = {c: float(np.sqrt(np.mean(np.sum(np.concatenate(e) ** 2, 1)))) if e else float("nan")
           for c, e in per.items()}
    return {c: inv(T) for c, T in T_cw.items()}, T_wb, rms


def triangulation_check(K, dist, T_world_cam, pairs, spec):
    """pairs: list of ((ids0, uv0), (ids1, uv1)) of the same still board seen by the first two cameras.
    Triangulates the common corners and compares neighbouring-corner distances with the square size
    (independent of the board poses). Returns {n, mean_mm, p95_mm} or None."""
    c0, c1 = list(T_world_cam)[:2]
    P = {c: inv(T_world_cam[c])[:3] for c in (c0, c1)}
    sq = spec["square_mm"] / 1000.0
    nx = spec["squares_x"] - 1                            # inner corners per row
    errs = []
    for (ids0, uv0), (ids1, uv1) in pairs:
        common = np.intersect1d(ids0, ids1)
        if len(common) < 4:
            continue
        pos0 = {int(k): j for j, k in enumerate(ids0)}
        pos1 = {int(k): j for j, k in enumerate(ids1)}
        n0 = undistort(uv0[[pos0[int(k)] for k in common]], K[c0], dist[c0])
        n1 = undistort(uv1[[pos1[int(k)] for k in common]], K[c1], dist[c1])
        X = {int(k): triangulate([P[c0], P[c1]], [a, b]) for k, a, b in zip(common, n0, n1)}
        for k, x in X.items():
            for nb in (k + 1, k + nx):                    # right and lower neighbours
                if nb in X and (nb != k + 1 or (k + 1) % nx):
                    errs.append(abs(np.linalg.norm(X[nb] - x) - sq))
    if not errs:
        return None
    errs = np.array(errs) * 1000
    return {"n": int(len(errs)), "mean_mm": round(float(errs.mean()), 2),
            "p95_mm": round(float(np.percentile(errs, 95)), 2)}


def fit_depth_correction(zt, zs, min_span):
    """Robust fit of 1/zt = a/zs + b (m). Pure scale (b = 0) if the distances span less than min_span.
    Returns the correction dict or None."""
    keep = np.isfinite(zs) & (zs > 0.15) & (np.abs(zs / zt - 1) < 0.25)   # wrong pixels (board edge, hand)
    if keep.sum() < 50:
        return None
    span = float(np.percentile(zt[keep], 95) - np.percentile(zt[keep], 5))
    affine = span >= min_span
    x, y = 1.0 / zs[keep], zt[keep]

    def res(p):
        a, b = (p[0], p[1]) if affine else (p[0], 0.0)
        return y - 1.0 / (a * x + b)
    sol = least_squares(res, [1.0, 0.0] if affine else [1.0], loss="soft_l1", f_scale=0.005)
    a, b = (float(sol.x[0]), float(sol.x[1])) if affine else (float(sol.x[0]), 0.0)
    corr = {"a": a, "b": b}
    r = zt - correct_depth(zs, corr)
    mad = 1.4826 * np.median(np.abs(r[keep] - np.median(r[keep])))
    keep &= np.abs(r) < max(3 * mad, 0.005)
    zc = correct_depth(zs[keep], corr)
    lo, hi = np.percentile(zt[keep], [5, 95])
    corr.update({
        "model": "1/z = a/z_sensor + b" if affine else
                 f"1/z = a/z_sensor (pure scale: board distances span only {span * 100:.0f} cm)",
        "n": int(keep.sum()),
        "z_range_m": [round(float(lo), 3), round(float(hi), 3)],
        "bias_mm_before": round(float(np.median(zs[keep] - zt[keep])) * 1000, 1),
        "err_mm": {"before": round(float(np.median(np.abs(zs[keep] - zt[keep]))) * 1000, 1),
                   "after": round(float(np.median(np.abs(zc - zt[keep]))) * 1000, 1)},
        "ratio_at_m": {f"{z:.2f}": round(float(a / (1 / z - b) / z), 4)
                       for z in np.round(np.linspace(lo, hi, 3), 2)},
    })
    return corr


# ----------------------------------------------------------------------------- hand-eye (world -> base)
def tag_object_points(size_m):
    """Tag corners in the tag frame (z out of the tag), in OpenCV's detection order TL, TR, BR, BL."""
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float64)


def handeye_initial_guess(obs, T_world_cam):
    """cv2.calibrateRobotWorldHandEye. Its equation cTw @ wTb = cTg @ gTb, with its 'camera' = our tag (rigid on
    the flange), 'world' = our table frame, 'gripper' = our end effector. Returns (T_base_world, T_ee_tag)."""
    R_tw, t_tw, R_eb, t_eb = [], [], [], []
    for o in obs:
        T_tag_world = inv(T_world_cam[o["cam"]] @ o["T_cam_tag"])
        T_ee_base = inv(o["T_base_ee"])
        R_tw.append(T_tag_world[:3, :3]); t_tw.append(T_tag_world[:3, 3:].copy())
        R_eb.append(T_ee_base[:3, :3]); t_eb.append(T_ee_base[:3, 3:].copy())
    R_wb, t_wb, R_te, t_te = cv2.calibrateRobotWorldHandEye(R_tw, t_tw, R_eb, t_eb,
                                                            method=cv2.CALIB_ROBOT_WORLD_HAND_EYE_SHAH)
    T_world_base = np.eye(4); T_world_base[:3, :3] = R_wb; T_world_base[:3, 3] = t_wb.ravel()
    T_tag_ee = np.eye(4); T_tag_ee[:3, :3] = R_te; T_tag_ee[:3, 3] = t_te.ravel()
    return inv(T_world_base), inv(T_tag_ee)


def handeye_refine(obs, K, dist, T_world_cam, X0, Y0, obj, fit_scale=False):
    """Least squares on the tag-corner reprojection. Per observation: T_base_ee @ Y = X @ T_world_cam @ T_cam_tag,
    X = T_base_world, Y = T_ee_tag. fit_scale: a free scale on the camera translations (scale check).
    Returns X, Y, s, per-observation residuals (4,2)."""
    def unpack(x):
        return rt_to_T(x[0:3], x[3:6]), rt_to_T(x[6:9], x[9:12]), float(np.exp(x[12])) if fit_scale else 1.0

    def predict(x):
        X, Y, s = unpack(x)
        X_inv = inv(X)
        out = []
        for o in obs:
            T_wc = T_world_cam[o["cam"]].copy()
            T_wc[:3, 3] *= s
            rvec, tvec = T_to_rt(inv(T_wc) @ X_inv @ o["T_base_ee"] @ Y)
            proj, _ = cv2.projectPoints(obj, rvec, tvec, K[o["cam"]], dist[o["cam"]])
            out.append(proj.reshape(4, 2) - o["uv"])
        return out

    x0 = list(np.r_[T_to_rt(X0)]) + list(np.r_[T_to_rt(Y0)]) + ([0.0] if fit_scale else [])
    sol = least_squares(lambda x: np.concatenate(predict(x)).ravel(), np.array(x0), loss="huber", f_scale=2.0,
                        x_scale="jac", max_nfev=500)
    X, Y, s = unpack(sol.x)
    return X, Y, s, predict(sol.x)


def handeye_solve(obs, K, dist, T_world_cam, obj, fit_scale=False):
    X0, Y0 = handeye_initial_guess(obs, T_world_cam)
    return handeye_refine(obs, K, dist, T_world_cam, X0, Y0, obj, fit_scale)


def handeye_report(obs, T_world_cam, X, Y, res):
    """Per observation: reprojection RMS px, and the gap between the tag pose seen by the camera and the one
    predicted from the robot chain (mm, deg)."""
    rows = []
    X_inv = inv(X)
    for o, r in zip(obs, res):
        T_cam = T_world_cam[o["cam"]] @ o["T_cam_tag"]
        T_rob = X_inv @ o["T_base_ee"] @ Y
        rows.append({"pose": o["pose"], "cam": o["cam"],
                     "rms_px": round(float(np.sqrt(np.mean(np.sum(r ** 2, 1)))), 2),
                     "pos_mm": round(float(np.linalg.norm(T_cam[:3, 3] - T_rob[:3, 3]) * 1000), 1),
                     "rot_deg": round(rot_deg(inv(T_rob) @ T_cam), 2)})
    return rows


def handeye_summary(rows):
    a = lambda k: np.array([r[k] for r in rows])  # noqa: E731
    return {"n": len(rows), "rms_px": round(float(np.sqrt(np.mean(a("rms_px") ** 2))), 2),
            "pos_mm_median": round(float(np.median(a("pos_mm"))), 1), "pos_mm_max": round(float(a("pos_mm").max()), 1),
            "rot_deg_median": round(float(np.median(a("rot_deg"))), 2), "rot_deg_max": round(float(a("rot_deg").max()), 2)}
