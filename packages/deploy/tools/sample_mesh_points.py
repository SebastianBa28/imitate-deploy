"""Sample the object points (the policy's fixed slots) evenly over each mesh's surface, once, in the mesh frame.

    cd packages/deploy
    pixi run --as-is -e pose python tools/sample_mesh_points.py            # cube 200, tray 300 (vision.n_points)
    pixi run --as-is -e pose python tools/sample_mesh_points.py --all-faces   # also the face the object stands on

Writes config/meshes/<object>_points.npy (N x 3, metres, mesh frame; row k = slot k of that object) and
<object>_points.png (three views). At run time the slots are these points moved by the tracked pose, so a slot
stays on the same physical point of the object.
Even spacing: a dense area-weighted random sample (--dense points), then farthest-point sampling down to N (each
next point is the one farthest from those already chosen), so the points cover the whole surface without clumps.
Faces that point down (-z in the mesh frame: the face the object stands on, never seen by a camera; the policy was
trained on points from seen surfaces) are left out unless --all-faces. The trackers (tools/fp_scene.py, fp_live.py)
turn symmetric objects so that the mesh's -z face is the one on the table (fp_scene.canonical_pose).
Seeded: the same mesh gives the same points.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

DEPLOY = Path(__file__).resolve().parents[1]
MESHES = DEPLOY / "config" / "meshes"


def farthest_points(P, n, rng):
    """n indices into P (M x 3) by farthest-point sampling, starting from a random point."""
    idx = np.empty(n, dtype=np.int64)
    idx[0] = rng.integers(len(P))
    d = np.linalg.norm(P - P[idx[0]], axis=1)
    for k in range(1, n):
        idx[k] = int(np.argmax(d))
        d = np.minimum(d, np.linalg.norm(P - P[idx[k]], axis=1))
    return idx


def sample(mesh, n, dense, exclude_bottom, rng):
    import trimesh
    if exclude_bottom:
        keep = mesh.face_normals[:, 2] > -0.9
        mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[keep], process=False)
    P, _ = trimesh.sample.sample_surface(mesh, dense, seed=int(rng.integers(2**31)))
    return P[farthest_points(P, n, rng)]


def spacing(P):
    """Nearest-neighbour distance of each point (m)."""
    from scipy.spatial import cKDTree
    d, _ = cKDTree(P).query(P, k=2)
    return d[:, 1]


def plot(P, mesh, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(15, 5))
    for k, (elev, azim, title) in enumerate([(30, -60, "3D"), (90, -90, "top (x-y)"), (0, -90, "side (x-z)")]):
        ax = fig.add_subplot(1, 3, k + 1, projection="3d")
        ax.plot_trisurf(*mesh.vertices.T, triangles=mesh.faces, color=(0.8, 0.8, 0.8, 0.15), linewidth=0)
        ax.scatter(*P.T, s=6, c=P[:, 2], cmap="viridis", depthshade=False)
        ax.view_init(elev=elev, azim=azim)
        ax.set_box_aspect(np.ptp(mesh.vertices, axis=0))
        ax.set_title(f"{name}: {len(P)} points, {title}")
        ax.set_axis_off()
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    sys.path.insert(0, str(DEPLOY))
    from deploy import config as cfg
    vc = cfg.load()["vision"]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--objects", nargs="+", default=["cube", "tray"], help="mesh names, in vision.prompts order")
    ap.add_argument("--n", nargs="+", type=int, default=list(vc["n_points"]), help="points per object (default: "
                    "vision.n_points)")
    ap.add_argument("--dense", type=int, default=50000)
    ap.add_argument("--all-faces", action="store_true", help="also sample the downward faces (the bottom)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    if len(args.n) != len(args.objects):
        sys.exit(f"--n {args.n} needs one count per object {args.objects}")

    import trimesh
    rng = np.random.default_rng(args.seed)
    for name, n in zip(args.objects, args.n):
        mesh = trimesh.load(MESHES / f"{name}.obj", force="mesh")
        P = sample(mesh, n, args.dense, not args.all_faces, rng)
        np.save(MESHES / f"{name}_points.npy", P.astype(np.float32))
        plot(P, mesh, name, MESHES / f"{name}_points.png")
        s = 1e3 * spacing(P)
        print(f"{name}: {n} points over {mesh.area * 1e4:.0f} cm2 -> config/meshes/{name}_points.npy; spacing "
              f"{s.mean():.1f} mm mean ({s.min():.1f}-{s.max():.1f}); z {1e3 * P[:, 2].min():.0f}-"
              f"{1e3 * P[:, 2].max():.0f} mm ({'all faces' if args.all_faces else 'downward faces left out'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
