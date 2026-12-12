"""One Aria demonstration -> the robot's pick-and-place skill (config/skill_aria.yaml).

    cd packages/deploy
    python tools/extract_skill.py DATASET                    # rank the demos, use the most typical clean one
    python tools/extract_skill.py DATASET --episode 12       # this one
    python tools/extract_skill.py DATASET --episode 12 --frames 14,20,27,39,44   # keyframes picked by hand

DATASET = the LeRobot dataset folder (right-hand keypoints from the glasses + FoundationPose object points). Needs
numpy, pyarrow, pyyaml. Only Aria recordings are used; --exclude drops the fixed-camera ones (name prefix).

Keyframes (frame numbers of the episode, 10 fps):
  grasp     the fingers start to close (observation.grasp turns on)
  approach  the last frame before it with the palm at least --travel from its place at the grasp
  lift      the first frame after it with the palm that far away again
  place     the last frame before the fingers open
  release   the first frame after that with the palm --travel away again
What the robot takes from them (deploy/policies/scripted_pick.py):
  grasp.pitch_deg, roll_deg    how the palm is tilted (the human wrist frame, turned into ORCA palm axes)
  grasp.yaw_to_face_deg        where the fingers point, relative to the nearest cube face
  grasp.approach_dir           from the grasp back to the approach keyframe, in the hand's heading frame (x = fingers)
  lift.height_m                how high the cube was carried above where it stood
  place.cube_in_tray_m         the cube's centre in the tray frame at `place`
Every number is relative to the cube, the tray or the hand, so neither the glasses nor the demo's table need to be
aligned with the robot. `keyframes` keeps the wrist pose in the cube frame (tray frame for place and release), for
tracing. The fingers are NOT taken from the human: the ORCA uses its own preset (config/scripted_grasp.yaml).
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

DEPLOY = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(DEPLOY), str(DEPLOY.parent)]
from deploy.policies.scripted_pick import palm_rotation, pose_yaw, rot_z  # noqa: E402
from kinematics.hand_points import _kabsch, palm_alignment, palm_from_keypoints  # noqa: E402

KEYS = ("approach", "grasp", "lift", "place", "release")
FRAMES_OF = {"approach": "cube", "grasp": "cube", "lift": "cube", "place": "tray", "release": "tray"}


def load(folder):
    import pyarrow.parquet as pq
    t = pq.read_table(sorted(Path(folder).glob("data/**/*.parquet")))
    col = lambda n: np.asarray(t[n].to_pylist(), dtype=np.float64)   # noqa: E731
    d = {"ep": col("episode_index").astype(int).ravel(), "hand": col("observation.state").reshape(-1, 8, 3),
         "hand_ok": col("observation.state_valid").ravel() > 0.5, "grasp": col("observation.grasp").ravel() > 0.5,
         "obj": col("observation.object_points"), "obj_ok": col("observation.object_points_valid") > 0.5}
    return d, json.loads((Path(folder) / "meta" / "sources.json").read_text())


class Demo:
    """One episode: hand keypoints, palm poses and cube/tray poses per frame (NaN = not tracked)."""

    def __init__(self, d, e, mesh, slots, static_tray=False, round_item=False):
        m = d["ep"] == e
        self.hand, self.ok, self.closed = d["hand"][m], d["hand_ok"][m], d["grasp"][m]
        n = len(self.hand)
        self.T = {"cube": np.full((n, 4, 4), np.nan), "tray": np.full((n, 4, 4), np.nan)}
        for name, pts, s in (("cube", mesh[0], slots[0]), ("tray", mesh[1], slots[1])):
            for t in np.where(d["obj_ok"][m][:, s].all(1))[0]:
                R, p = _kabsch(pts, d["obj"][m][t, s])
                self.T[name][t] = np.eye(4)
                self.T[name][t, :3, :3], self.T[name][t, :3, 3] = R, p
        if static_tray:                       # the tray stands still: one pose for the episode, also where it is hidden
            ok = np.isfinite(self.T["tray"]).all((1, 2))
            if ok.any():
                T = self.T["tray"][np.where(ok)[0][0]].copy()
                T[:3, 3] = np.median(self.T["tray"][ok, :3, 3], axis=0)
                self.T["tray"][:] = T
        self.half = mesh[0][:, 2].max() / 2
        self.tray_half = np.abs(mesh[1][:, :2]).max(0)
        self.centre = self.T["cube"][:, :3, 3] + self.half * self.T["cube"][:, :3, 2]
        if round_item:                        # its tracked axis can be anything: upright at its centre, no yaw
            ok = np.isfinite(self.centre).all(1)
            self.T["cube"][ok] = np.eye(4)
            self.T["cube"][ok, :3, 3] = self.centre[ok] - [0, 0, self.half]
        A = palm_alignment()
        self.palm = np.full((n, 4, 4), np.nan)
        for t in np.where(self.ok)[0]:
            self.palm[t] = palm_from_keypoints(self.hand[t], A)
        self.palm_c = np.where(self.ok[:, None], self.hand[:, 5:8].mean(1), np.nan)

    def keyframes(self, travel):
        on = np.where(self.closed)[0]
        if not len(on) or on[-1] - on[0] + 1 != len(on):
            raise ValueError("not exactly one grasp")
        g, p = int(on[0]), int(on[-1])
        far = lambda ref: np.nan_to_num(np.linalg.norm(self.palm_c - self.palm_c[ref], axis=1)) >= travel   # noqa: E731
        before, after, out = np.where(far(g)[:g])[0], np.where(far(g)[g:p])[0], np.where(far(p)[p:])[0]
        if not (len(before) and len(after) and len(out)):
            raise ValueError(f"the palm never moves {100 * travel:.0f} cm before, between or after")
        return dict(zip(KEYS, (int(before[-1]), g, g + int(after[0]), p, p + int(out[0]))))

    def problems(self, kf):
        """Why this demo should not be used (tracking errors), [] = clean."""
        out = []
        g, p = kf["grasp"], kf["place"]
        if not all(self.ok[t] and np.isfinite(self.T["cube"][t]).all() and np.isfinite(self.T["tray"][t]).all()
                   for t in kf.values()):
            return ["hand or objects not tracked at a keyframe"]
        near = np.linalg.norm(self.hand[g, :3].mean(0) - self.centre[g])
        if near > 0.06:
            out.append(f"the fingers close {100 * near:.0f} cm from the tracked cube")
        dz = self.centre[g, 2] - self.half - self.T["tray"][g, 2, 3]       # undersides (the cube's axis may be off)
        if abs(dz) > 0.03:
            out.append(f"cube and tray {1e3 * dz:+.0f} mm apart in height")
        if np.any(np.abs(self.in_tray(p)[:2]) > self.tray_half - self.half):
            out.append("the cube is not inside the tray when released")
        return out

    def in_tray(self, t):
        return (np.linalg.inv(self.T["tray"][t]) @ np.append(self.centre[t], 1))[:3]

    def skill(self, kf, round_item=False):
        g, p = kf["grasp"], kf["place"]
        R = self.palm[g, :3, :3]
        yaw, pitch = np.arctan2(R[1, 2], R[0, 2]), -np.arcsin(np.clip(R[2, 2], -1, 1))
        r = palm_rotation(yaw, pitch).T @ R                       # what is left is a turn about the fingers
        roll = np.arctan2(r[1, 0], r[0, 0])
        face = 0.0 if round_item else (yaw - pose_yaw(self.T["cube"][g]) + np.pi / 4) % (np.pi / 2) - np.pi / 4
        away = rot_z(-yaw) @ (self.palm_c[kf["approach"]] - self.palm_c[g])
        carried = self.centre[g:p + 1, 2]
        return {"grasp": {"pitch_deg": round(float(np.degrees(pitch)), 1), "roll_deg": round(float(np.degrees(roll)), 1),
                          "yaw_to_face_deg": round(float(np.degrees(face)), 1), **({"round": True} if round_item else {}),
                          "approach_dir": [round(float(v), 3) for v in away / np.linalg.norm(away)]},
                "lift": {"height_m": round(float(np.nanmax(carried) - carried[0]), 3)},
                "place": {"cube_in_tray_m": [round(float(v), 4) for v in self.in_tray(p)]}}

    def wrist_in(self, name, t, ref):
        return np.linalg.inv(self.T[name][ref]) @ self.palm[t]


def features(s):
    g = s["grasp"]
    return np.array([g["pitch_deg"] / 5, g["roll_deg"] / 5, g["yaw_to_face_deg"] / 10, *(3 * np.array(g["approach_dir"])),
                     s["lift"]["height_m"] / 0.03, *(np.array(s["place"]["cube_in_tray_m"]) / 0.015)])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset")
    ap.add_argument("--episode", type=int)
    ap.add_argument("--frames", help="approach,grasp,lift,place,release frame numbers (default: automatic)")
    ap.add_argument("--travel", type=float, default=0.08)
    ap.add_argument("--exclude", default="rubiks_insc", help="recordings with this name prefix (not from the glasses)")
    ap.add_argument("--out", default=str(DEPLOY / "config" / "skill_aria.yaml"))
    ap.add_argument("--objects", default="cube,tray",
                    help="the item and the tray: config/meshes/<name>_points.npy (or --mesh-dir), in the dataset's slot order")
    ap.add_argument("--mesh-dir", default=str(DEPLOY / "config" / "meshes"))
    ap.add_argument("--slots", help="their names in the dataset's meta/objects.json (several objects in one dataset), "
                                    "e.g. 'tin can,metal bowl'; default: the item's slots first, then the tray's")
    ap.add_argument("--round", action="store_true",
                    help="the item is round (a can): only its centre is used, no face to turn the fingers to")
    ap.add_argument("--static-tray", action="store_true",
                    help="the tray never moves in the demo: its median pose stands in where it is hidden")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.frames and a.episode is None:
        ap.error("--frames needs --episode")

    d, names = load(a.dataset)
    objs = a.objects.split(",")
    mesh = [np.load(Path(a.mesh_dir) / f"{n}_points.npy").astype(float) for n in objs]
    if a.slots:
        meta = json.loads((Path(a.dataset) / "meta" / "objects.json").read_text())
        start = np.cumsum([0] + list(meta["n_points"]))
        slots = []
        for n, P in zip(a.slots.split(","), mesh):
            i = meta["object_names"].index(n.strip())
            if meta["n_points"][i] != len(P):
                raise SystemExit(f"{n}: {meta['n_points'][i]} slots in the dataset, {len(P)} mesh points")
            slots.append(slice(int(start[i]), int(start[i + 1])))
    else:
        slots = [slice(0, len(mesh[0])), slice(len(mesh[0]), len(mesh[0]) + len(mesh[1]))]
    good, bad = {}, {}
    for e in ([a.episode] if a.episode is not None else range(len(names))):
        if names[e].startswith(a.exclude):
            bad[e] = ["not an Aria recording"]
            continue
        demo = Demo(d, e, mesh, slots, a.static_tray, a.round)
        try:
            kf = dict(zip(KEYS, map(int, a.frames.split(",")))) if a.frames else demo.keyframes(a.travel)
            bad_why = demo.problems(kf)
        except ValueError as why:
            bad_why = [str(why)]
        if bad_why:
            bad[e] = bad_why
        else:
            good[e] = (demo, kf, demo.skill(kf, a.round))
    for e, why in bad.items():
        print(f"  not used: {e:3d} {names[e]}: {'; '.join(why)}")
    if not good:
        raise SystemExit("no usable demo")
    F = {e: features(s) for e, (_, _, s) in good.items()}
    med = np.median(list(F.values()), axis=0)
    order = sorted(good, key=lambda e: np.linalg.norm(F[e] - med))
    e = order[0]
    if len(order) > 1:
        print(f"{len(good)} clean demos; the most typical: " + ", ".join(f"{i} ({names[i]})" for i in order[:5]))
    demo, kf, skill = good[e]

    ref = {"cube": kf["grasp"], "tray": kf["place"]}
    trace = {}
    for k, t in kf.items():
        o = FRAMES_OF[k]
        trace[k] = {"frame": t, "time_s": t / 10, "relative_to": o,
                    "wrist_pose": [[round(float(v), 4) for v in row] for row in demo.wrist_in(o, t, ref[o])[:3]]}
    doc = {"source": {"dataset": Path(a.dataset).resolve().name, "episode": e, "recording": names[e], "objects": objs,
                      "keyframes": "by hand" if a.frames else "automatic"}, **skill, "keyframes": trace}
    text = ("# Pick-and-place skill from one Aria demonstration, written by tools/extract_skill.py: don't edit by hand.\n"
            f"# Read by deploy/policies/scripted_pick.py; meaning of each number: the docstring of extract_skill.py.\n"
            + yaml.safe_dump(doc, sort_keys=False, default_flow_style=None, width=110))
    print(text)
    if not a.dry_run:
        Path(a.out).write_text(text)
        print(f"written to {a.out}")


if __name__ == "__main__":
    main()
