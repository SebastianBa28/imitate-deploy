"""Pose helpers. Quaternions are (x, y, z, w) as in ROS and scipy. T_a_b maps b-frame points into a."""
import numpy as np


def quat_normalize(q):
    q = np.asarray(q, dtype=np.float64)
    return q / np.linalg.norm(q)


def quat_to_matrix(q):
    x, y, z, w = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def pose_to_matrix(position, quat):
    T = np.eye(4)
    T[:3, :3] = quat_to_matrix(quat)
    T[:3, 3] = position
    return T


def wrist_frame(wrist, index_mcp, pinky_mcp):
    """T_ref_wrist (4x4) from three hand keypoints given in any frame `ref` (Aria landmarks 5, 8, 17).

    Origin at the wrist; +z towards the knuckles (the midpoint of index and pinky MCP), +x from index to
    pinky (made perpendicular to z), +y = z cross x, which points out of the palm for a right hand.
    These are the axes of the ORCA palm frame (orca_kinematics), so the two differ by a small, roughly
    constant offset. Raises ValueError for NaN or degenerate (collinear) points.
    """
    w, i, p = (np.asarray(v, dtype=np.float64) for v in (wrist, index_mcp, pinky_mcp))
    if not np.all(np.isfinite([w, i, p])):
        raise ValueError("wrist_frame: NaN keypoint")
    z = (i + p) / 2 - w
    nz = np.linalg.norm(z)
    if nz < 1e-6:
        raise ValueError("wrist_frame: degenerate keypoints")
    z = z / nz
    x = (p - i) - np.dot(p - i, z) * z
    nx = np.linalg.norm(x)
    if nx < 1e-6:
        raise ValueError("wrist_frame: degenerate keypoints")
    x = x / nx
    T = np.eye(4)
    T[:3, :3] = np.stack([x, np.cross(z, x), z], axis=1)
    T[:3, 3] = w
    return T


def matrix_to_quat(R):
    """Rotation matrix (3x3) -> quaternion (x, y, z, w)."""
    R = np.asarray(R, dtype=np.float64)
    t = np.trace(R)
    if t > 0:
        s = 2 * np.sqrt(1 + t)
        q = np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, s / 4])
    else:
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = 2 * np.sqrt(1 + R[i, i] - R[j, j] - R[k, k])
        q = np.zeros(4)
        q[i] = s / 4
        q[j] = (R[j, i] + R[i, j]) / s
        q[k] = (R[k, i] + R[i, k]) / s
        q[3] = (R[k, j] - R[j, k]) / s
    return quat_normalize(q)
