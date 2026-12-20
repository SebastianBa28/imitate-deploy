"""Metric meshes (metres) of the two task objects for FoundationPose, from measured sizes (2026-12-09).

    pixi run -e pose python tools/make_box_meshes.py        # writes config/meshes/{cube,tray}.obj

cube: Rubik's cube, 57.5 mm. tray: open tray, outside 295 x 195 x 75 mm, walls and floor 4 mm.
Origin: the centre of the bottom face; z up (the tray's opening at +z). Untextured: FoundationPose
then matches on shape and depth only. Subdivided to <= 5 mm edges so the mesh points cover the surfaces evenly.
"""
from pathlib import Path

import numpy as np
import trimesh

OUT = Path(__file__).resolve().parents[1] / "config" / "meshes"
CUBE = 0.0575
TRAY = (0.295, 0.195, 0.075)   # x, y, z outside
WALL = 0.004


def box(ext, centre):
    return trimesh.creation.box(extents=ext, transform=trimesh.transformations.translation_matrix(centre))


def finish(m):
    m.merge_vertices()
    v, f = trimesh.remesh.subdivide_to_size(m.vertices, m.faces, max_edge=0.005)
    return trimesh.Trimesh(v, f, process=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cube = finish(box([CUBE] * 3, [0, 0, CUBE / 2]))
    L, W, H = TRAY
    h = H - WALL
    parts = [box([L, W, WALL], [0, 0, WALL / 2]),                                    # floor
             box([L, WALL, h], [0, (W - WALL) / 2, WALL + h / 2]),                    # long walls
             box([L, WALL, h], [0, -(W - WALL) / 2, WALL + h / 2]),
             box([WALL, W - 2 * WALL, h], [(L - WALL) / 2, 0, WALL + h / 2]),         # short walls
             box([WALL, W - 2 * WALL, h], [-(L - WALL) / 2, 0, WALL + h / 2])]
    tray = finish(trimesh.util.concatenate(parts))
    for name, m in (("cube", cube), ("tray", tray)):
        path = OUT / f"{name}.obj"
        m.export(path)
        print(f"{path}: {len(m.vertices)} vertices, {len(m.faces)} faces, extents {np.round(m.extents * 1e3, 1)} mm")


if __name__ == "__main__":
    main()
