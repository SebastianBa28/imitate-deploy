"""Pick and place from one Aria demonstration: put the cube in the tray (policy.scripted in station.yaml, see
config/station_scripted.yaml).

method: aria   The motion comes from config/skill_aria.yaml (tools/extract_skill.py): how the palm is turned at the
               grasp, the direction it comes from, how high the cube is carried and where in the tray it is put, all
               relative to the cube or the tray. Each run places them on the cube and tray where they stand now.
method: fixed  The comparison: the flange waypoints of one successful run (config/fixed_waypoints.yaml, tools/
               trials.py nominal) replayed whatever the cube and tray do. Same phases, grasp, speeds and start pose;
               no look at the scene, so no lift check and no retry.
Not from the demonstration (the robot's own): the finger postures and where the cube sits between the fingers
(config/scripted_grasp.yaml), the speeds, the clearances.

The cube and tray poses come from the FoundationPose tracker's fixed slots (config/meshes/<object>_points.npy moved by
the pose, so a rigid fit gives the pose back). They are read in `locate`, before the arm moves, and not used again
except to check the grasp and, at the end, whether the cube is in the tray.

Phases (Action.info["phase"] = index in PHASES; `note` = what policy_node shows as "phase: <note>"):
  detect     arm held, hand open; asks the tracker to find the objects anew (`tracker_command`), waits for fresh poses
  locate     cube and tray poses averaged over locate_s, refused if they move or make no sense; then the plan
  rise       straight up to the travel height (only if the hand starts below it)
  above      the start of the approach, at the travel height
  aim        down the approach to aim_back_m before the grasp, clear of the cube; corrected there until the grasp
             point is where it should be (see below)
  descend    the rest of the approach with that correction, the cube to its place in the hand (object_in_palm_m)
  close      fingers `open` -> `grasp` + squeeze_deg
  lift       straight up to the travel height
  check      arm held check_s: is the tracked cube still standing where it was picked (within miss_height_m of its
             height then)? While the hand covers the cube its tracked pose is dragged 1-3 cm, so it is only read up
             here, where the camera sees the table again; a held cube may be tracked only part of the way up (49-58 mm
             of a 190 mm lift on 2026-12-12), so "not on the table" counts as held. Not tracked at all: carries on.
               missed -> reopen (in place: the cube is on the table, nothing drops), then
                         relocate: fresh poses from the running tracker (no new registration), plan, straight to `above`;
                         if the tracked cube is now more than retrack_m from where it was planned (the tracker may stay
                         where the hand dragged it), detect again first, from where the hand is.
                         If that fails (relocate_timeout_s / detect_timeout_s): back to the start pose, detect there.
                         At most max_retries times, and only while there is time left for another try (time_limit_s).
  transport  over the demonstrated place in the tray, at the travel height
  place      down to the demonstrated height, or as low as the hand stays clear of the tray
  release    fingers open
  retreat    straight up
  verify     wait verify_s, is the cube in the tray? Then `finished` (policy_node goes idle)

Adapting the demonstration to this robot (each run logs what was done, "plan" in the log):
  - the finger direction is taken from whichever cube face keeps it closest to finger_yaw_deg
  - the palm's tilt is used in full if the fingers clear table and tray, else reduced in steps down to palm-down
  - the approach is made at least min_approach_deg steep, so the fingers come down around the cube
  - every waypoint must lie in arm.workspace, else the next finger direction / tilt is tried
  - the cube's and the tray's rotation are used as tracked (the cube looks the same every 90 deg, the tray every 180)
Every arm move is a straight line with a smooth speed profile. A move ends when the measured flange is there (reach_tol_m,
reach_tol_deg; a precise move: the hand's grasp point, from the measured flange + the hand model); if it isn't within step_timeout_s (precise_timeout_s)
after the profile's end the run stops with an error (policy_node: status fault, the arm keeps its last target), it never
carries on from the wrong place.
The real arm lags 1-2 s behind its command and then settles off it, steadily: 6-13 mm and 3-10 deg depending on the
pose (2026-12-12; earlier "12 mm / 7 deg short", sim2real branch). The grasp point is ~20 cm from the flange, so that
put the hand 3-4 cm off the cube, every time, before it touched it. The moves that must be exact (PRECISE: aim, descend,
transport, place) therefore correct themselves once the profile has ended and the arm has settled (settled_*): at most
every correct_every_s the command is pushed past the target by correct_gain x the remaining error at the grasp point, up
to max_correction_m / max_correction_deg, until the grasp point is within precise_tol_m / precise_tol_deg. That happens
at `aim`, clear of the cube; `descend` (and `place`, after `transport`) start with that correction (KEEP_OFFSET). The
other moves only need to get roughly there (reach_tol_*). Each run logs its corrections ("aims").
In preview nothing moves, so each move counts as done when its profile ends and the grasp check passes.
Each run adds a line to runs_file (JSON: method, outcome, duration, phase, retries, poses, plan); tools/trials.py.

task: pour (policy.scripted.task, config/station_scripted_pour.yaml; deploy/policies/pour.py): the "cube" is a can,
picked from the side, and the "tray" is a bowl; after `check`, instead of transport / place / release:
  to_pour    to where the demonstration started tilting the can, beside the bowl (precise: corrected there)
  pour       the tilt to the demonstrated peak (pour.turn_deg_s), the correction of to_pour kept
  hold       pour.hold_s (null: the demonstration's)
  unpour     back to the pour start
  return     above where the can was picked (precise)
  put_down   down to where it was picked (pour.put_down_clear_m above the table), the correction kept
  release    fingers open
  retreat    back out along the approach (not straight up: the fingers are around the can)
  verify     is the can standing where it was picked? Then `finished`
The plan (after `locate`) searches the grasp direction and the side of the bowl to pour from (pour.py, `variants`) for
one the arm can follow, with IK, and logs which (plan.d_grasp / d_pour, the joint margin). Retries prefer the same.
That takes seconds, so it runs in a thread (phase `plan`, arm and hand held): a tick that blocks makes policy_node
see the hand and arm states as stale (0.2 s) and stop the run.
"""
import json
import threading
import time
from pathlib import Path

import numpy as np
import yaml

from deploy import config as cfg
from deploy.policies.base import Action, Policy
from deploy.policies.pour import PourPlanner
from kinematics import hand
from kinematics.hand_points import RobotHand, _kabsch, orca_keypoints, transform_points
from kinematics.orca_kinematics import FINGERS
from kinematics.transforms import matrix_to_quat, pose_to_matrix, quat_normalize, quat_to_matrix

# "lower" is no longer used (it came down on the cube with the fingers closed); kept so the phase numbers stay as logged
PHASES = ("detect", "locate", "rise", "above", "descend", "close", "lift", "lower", "reopen", "back", "transport",
          "place", "release", "retreat", "verify", "done", "check", "relocate", "aim",
          "to_pour", "pour", "hold", "unpour", "return", "put_down", "plan")
WAYPOINTS = ("above", "grasp", "lift", "over", "place")
PRECISE = ("aim", "descend", "transport", "place",        # moves corrected until the grasp point is there
           "to_pour", "return", "put_down")
KEEP_OFFSET = ("descend", "place", "pour", "unpour", "put_down")   # ... starting with the previous move's correction
FLEX = ("mcp", "pip", "dip")                              # joints that close a finger (positive = closing)


class RunFailed(RuntimeError):
    """Stops the run; policy_node shows the message."""


def load_hand(path, squeeze_deg, wrist_rad):
    """config/scripted_grasp.yaml -> ({"open", "grasp", "squeeze"}: 17 joints rad, object_in_palm_m)."""
    d = yaml.safe_load(Path(path).read_text())
    post = {}
    for name in ("open", "grasp"):
        jd = d[name]["joints_deg"]
        post[name] = np.deg2rad([float(jd.get(j, 0.0)) for j in hand.JOINT_NAMES])
    flex = np.array([j.endswith(FLEX) for j in hand.JOINT_NAMES])
    post["squeeze"] = post["grasp"] + flex * np.deg2rad(squeeze_deg)
    for q in post.values():
        q[hand.JOINT_NAMES.index("wrist")] = wrist_rad
    return {k: hand.clamp_rad(q) for k, q in post.items()}, np.asarray(d["object_in_palm_m"], dtype=np.float64)


def slerp(q0, q1, a):
    q0, q1 = quat_normalize(q0), quat_normalize(q1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        return quat_normalize(q0 + a * (q1 - q0))
    th = np.arccos(d)
    return (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)


def rot_deg(q0, q1):
    return float(np.degrees(2 * np.arccos(np.clip(abs(quat_normalize(q0) @ quat_normalize(q1)), 0, 1))))


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def pose_yaw(T):
    return float(np.arctan2(T[1, 0], T[0, 0]))


def palm_rotation(yaw, pitch, roll=0.0):
    """Palm facing down, fingers pointing along `yaw` (base frame, rad) and `pitch` below the horizontal, then
    turned by `roll` about the fingers."""
    z = np.array([np.cos(yaw) * np.cos(pitch), np.sin(yaw) * np.cos(pitch), -np.sin(pitch)])
    x = np.array([np.sin(yaw), -np.cos(yaw), 0.0])
    return np.column_stack([x, np.cross(z, x), z]) @ rot_z(roll)


def rot_scale(R, s, max_rad=None):
    """The rotation R scaled to s times its angle (same axis), at most max_rad."""
    ang = float(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))
    if ang < 1e-9:
        return np.eye(3)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2 * np.sin(ang))
    a = s * ang if max_rad is None else min(s * ang, max_rad)
    K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


class Move:
    """Straight flange move with a minimum-jerk profile (peak speed 1.875 x the mean; `speed` is the peak), plus a
    correction (off_p, off_R) for an arm that settles off its command. Errors and corrections are taken at the tool
    point X (flange -> the hand's grasp point): about 20 cm from the flange, where a few degrees of the arm's
    rotation error become centimetres. `offset` carries a previous move's correction over (the arm's error barely
    changes over a few cm)."""

    def __init__(self, t, start, goal, speed, speed_deg, X=None, offset=None, at_tool=False):
        self.t0, self.start, self.goal = t, start, goal
        self.X = np.eye(4) if X is None else X
        a, b = (self.tool(*start)[:3, 3], self.tool(*goal)[:3, 3]) if at_tool else (start[0], goal[0])
        self.T = 1.875 * max(np.linalg.norm(b - a) / speed, rot_deg(start[1], goal[1]) / speed_deg, 0.1)
        self.Xi = np.linalg.inv(self.X)
        self.off_p, self.off_R = (np.zeros(3), np.eye(3)) if offset is None else (offset[0].copy(), offset[1].copy())
        self.t_corr, self.n_corr = t + self.T, 0

    def tool(self, pos, quat):
        return pose_to_matrix(pos, quat) @ self.X

    def at(self, t):
        u = np.clip((t - self.t0) / self.T, 0.0, 1.0)
        a = u ** 3 * (10 - 15 * u + 6 * u * u)
        T = self.tool(self.start[0] + a * (self.goal[0] - self.start[0]), slerp(self.start[1], self.goal[1], a))
        T[:3, :3], T[:3, 3] = self.off_R @ T[:3, :3], T[:3, 3] + self.off_p
        F = T @ self.Xi
        return F[:3, 3].copy(), matrix_to_quat(F[:3, :3])

    def error(self, pos, quat):
        """(m, deg) between the measured tool pose (flange pos, quat) and the goal's."""
        G, M = self.tool(*self.goal), self.tool(pos, quat)
        return float(np.linalg.norm(G[:3, 3] - M[:3, 3])), rot_deg(matrix_to_quat(G[:3, :3]), matrix_to_quat(M[:3, :3]))

    def correct(self, t, pos, quat, gain, max_m, max_rad):
        """Push the command past the goal by gain x the measured tool error (capped)."""
        G, M = self.tool(*self.goal), self.tool(pos, quat)
        self.off_p = self.off_p + gain * (G[:3, 3] - M[:3, 3])
        n = np.linalg.norm(self.off_p)
        if n > max_m:
            self.off_p *= max_m / n
        self.off_R = rot_scale(rot_scale(G[:3, :3] @ M[:3, :3].T, gain) @ self.off_R, 1.0, max_rad)
        self.t_corr, self.n_corr = t, self.n_corr + 1


class ScriptedPickPolicy(Policy):
    needs_object_points = True
    checks_objects_itself = True         # policy_node: object points may be missing or old, this policy copes

    def __init__(self, checkpoint, conf):
        super().__init__(checkpoint, conf)
        pc, vc = conf["policy"], conf["vision"]
        if vc.get("backend") != "foundationpose":
            raise ValueError("ScriptedPickPolicy needs vision.backend: foundationpose (it reads object poses)")
        s = self.s = pc["scripted"]
        wrist = np.deg2rad(pc["retarget"]["wrist_deg"])
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], wrist_q=wrist)
        self.post, self.obj_in_palm = load_hand(cfg.resolve(s["hand_file"]), s["squeeze_deg"], wrist)
        # close_share: {finger: share} how far that finger closes from `open` towards grasp / squeeze (default 1; 0 =
        # stays open): a finger that would push the object rather than hold it (the can's pinky, 2026-12-13)
        share = s.get("close_share") or {}
        bad = [f for f in share if f not in FINGERS]
        if bad:
            raise ValueError(f"policy.scripted.close_share: {bad} are not fingers ({', '.join(FINGERS)})")
        k = np.array([float(share.get(j.split("_")[0], 1.0)) for j in hand.JOINT_NAMES])
        for name in ("grasp", "squeeze"):
            self.post[name] = self.post["open"] + k * (self.post[name] - self.post["open"])
        mesh = cfg.resolve(vc["fp"]["mesh_dir"])
        names, counts = vc["fp"]["objects"], vc["n_points"]
        self.mesh = [np.load(mesh / f"{n}_points.npy").astype(np.float64) for n in names]
        if [len(m) for m in self.mesh] != list(counts):
            raise ValueError(f"mesh points {[len(m) for m in self.mesh]} != vision.n_points {counts}")
        self.cube_i, self.box_i = s["cube_index"], s["box_index"]
        # both meshes stand on z = 0, centred in x, y
        self.cube_half = self.mesh[self.cube_i].max(0)[2] / 2
        b = self.mesh[self.box_i]
        self.box_half, self.box_h = np.abs(b[:, :2]).max(0), float(b[:, 2].max())
        ws = conf["arm"]["workspace"]
        self.ws = np.array([ws["x"], ws["y"], ws["z"]], dtype=np.float64)
        self.method = s["method"]
        self.task = s.get("task", "place")
        # speed_at: tool = speed_m_s is the grasp point's (the point moved straight); flange (default) = the flange's.
        # They differ on big turns: the pour tilts the can 113 deg with the flange ~19 cm off, and moves it 46 cm
        self.at_tool = s.get("speed_at", "flange") == "tool"
        if self.task not in ("place", "pour"):
            raise ValueError(f"policy.scripted.task must be place or pour, not {self.task!r}")
        if self.task == "pour":
            if self.method != "aria":
                raise ValueError("task: pour needs method: aria (no fixed waypoints for it)")
            k = self.skill = yaml.safe_load(cfg.resolve(s["skill_file"]).read_text())
            if "pour" not in k:
                raise ValueError(f"{s['skill_file']} is not a pour skill (tools/extract_skill.py --pour)")
            self.round = True
            pp = self.pour = s["pour"]
            self.hold_s = float(k["pour"]["hold_s"] if pp["hold_s"] is None else pp["hold_s"])
            self.q_home = np.deg2rad(pp["home_joints_deg"])
            about = lambda q: (np.concatenate([self.robot.model.finger_points(f, q) for f in FINGERS]   # noqa: E731
                                              + [orca_keypoints(q, self.robot.model)]) - self.obj_in_palm)
            self.planner = PourPlanner(k, pp, s, self.ws, self.mesh[self.cube_i], self.mesh[self.box_i],
                                       about(self.post["open"]), about(self.post["squeeze"]))
        elif self.method == "aria":
            k = self.skill = yaml.safe_load(cfg.resolve(s["skill_file"]).read_text())
            self.tilt = np.deg2rad([k["grasp"]["pitch_deg"], k["grasp"]["roll_deg"]])
            self.yaw_to_face = np.deg2rad(k["grasp"]["yaw_to_face_deg"])
            self.round = bool(k["grasp"].get("round", False))     # a can: no faces, any finger direction fits
            self.approach = np.asarray(k["grasp"]["approach_dir"], dtype=np.float64)
            lo = np.deg2rad(s["min_approach_deg"])            # at least this steep
            side = np.linalg.norm(self.approach[:2])
            if np.arctan2(self.approach[2], side) < lo:
                self.approach[:2] *= np.cos(lo) / max(side, 1e-9)
                self.approach[2] = np.sin(lo)
            self.approach /= np.linalg.norm(self.approach)
            self.lift_h, self.in_tray = k["lift"]["height_m"], np.asarray(k["place"]["cube_in_tray_m"], dtype=np.float64)
        elif self.method == "fixed":
            self.round = False
            w = yaml.safe_load(cfg.resolve(s["waypoints_file"]).read_text())
            self.fixed = {n: (np.array(w[n][:3]), quat_normalize(w[n][3:])) for n in WAYPOINTS}
        else:
            raise ValueError(f"policy.scripted.method must be aria or fixed, not {self.method!r}")
        home = conf["arm"].get("home")
        self.home = None if home is None or not s["start_at_home"] else (np.array(home[:3]), quat_normalize(home[3:]))
        self.stale_s = float(vc.get("stale_s", 2.0))
        self.tracker_command = None      # policy_node sends this to the tracker and clears it
        # hand outline in the palm frame: every finger joint and tip, for the open hand and the closed one
        self.outline = np.concatenate([
            np.concatenate([self.robot.model.finger_points(f, q) for f in FINGERS]
                           + [orca_keypoints(q, self.robot.model)]) for q in self.post.values()])
        self.runs_file = cfg.resolve(s["runs_file"]) if s.get("runs_file") else None
        self.previewing = False          # set by policy_node before reset
        self.plan_in_thread = True       # pour: plan in a thread (False: in the tick, for offline runs)
        # close_stages: {finger: [from, to]} share of close_s over which that finger's joints close (default [0, 1])
        stages = s.get("close_stages") or {}
        bad = [f for f in stages if f not in FINGERS]
        if bad:
            raise ValueError(f"policy.scripted.close_stages: {bad} are not fingers ({', '.join(FINGERS)})")
        self.stage = np.array([stages.get(j.split("_")[0], [0.0, 1.0]) for j in hand.JOINT_NAMES], dtype=np.float64)
        if np.any(self.stage[:, 1] <= self.stage[:, 0]) or np.any(self.stage < 0) or np.any(self.stage > 1):
            raise ValueError(f"policy.scripted.close_stages: each [from, to] with 0 <= from < to <= 1, got {stages}")
        self.debug, self.note, self.finished, self.phase = {}, None, False, None

    # --- object poses -----------------------------------------------------------------------
    def _pose(self, obs, k):
        """4x4 pose of object k from its slots, or None if it isn't tracked now."""
        if obs.objects is None or obs.t - obs.objects.t > self.stale_s:
            return None
        P = obs.objects.xyz[obs.objects.obj_id == k].astype(np.float64)
        if len(P) != len(self.mesh[k]) or not np.isfinite(P).all():
            return None
        R, t = _kabsch(self.mesh[k], P)
        if np.linalg.norm(self.mesh[k] @ R.T + t - P, axis=1).max() > 0.003:
            return None                                   # not the rigid mesh: some other tracker's points
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, t
        return T

    def _centre(self, T):
        return T[:3, :3] @ np.array([0, 0, self.cube_half]) + T[:3, 3]

    # --- run --------------------------------------------------------------------------------
    def reset(self, obs):
        if obs.arm_pos is None:
            raise RuntimeError("needs the arm")
        if self.home is not None and not self.previewing:
            d, a = np.linalg.norm(obs.arm_pos - self.home[0]), rot_deg(obs.arm_quat, self.home[1])
            if d > self.s.get("home_tol_m", 0.03) or a > self.s.get("home_tol_deg", 10.0):
                raise RuntimeError(f"the arm is {1e3 * d:.0f} mm / {a:.0f} deg from its start pose: press Home first")
        self.finished, self.retries, self.in_place, self.misses, self.aims, self.hist = False, 0, False, [], [], []
        self.choice = None                   # pour: the grasp / pour turn chosen (a retry tries it first)
        self.planning = None                 # pour: (thread, result) while phase `plan` runs
        self.move = None
        T = np.eye(4)
        T[:3, 3] = self.obj_in_palm
        self.X = self.robot.flange_to_palm(obs.hand_q[self.robot.wrist_index]) @ T     # flange -> grasp point
        last_active = getattr(self, "t_now", None)          # the previous run's last tick (None: the first run)
        self.t_run = self.t_now = obs.t
        self.cube = self.box = self.plan = None
        self.start_pose = self.cmd = (obs.arm_pos.copy(), quat_normalize(obs.arm_quat))
        self.hand_from = self.hand_cmd = self.hand_to = self.post["open"]
        if self.method == "fixed":
            self.way = dict(self.fixed)
            g = self.way["grasp"]
            self.way["aim"] = (g[0] + [0.0, 0.0, self.s["aim_back_m"]], g[1])
            self._go(obs)
        else:
            # A registration made since the previous run (Track objects pressed after setting the scene up) and
            # recent: used as it is. Not one from a run: the hand drags the tracked object 1-3 cm while covering it.
            r, reuse = obs.tracker_registered_t, self.s.get("reuse_registration_s")
            if (reuse and r is not None and obs.t - r < reuse
                    and (last_active is None or r > last_active)):
                self._enter("detect", obs, note=f"detect (registered {obs.t - r:.0f} s ago: used as it is)")
                self.tracker_command, self.fresh_after = None, r
            else:
                self._enter("detect", obs)

    def ended(self, why):
        """policy_node: the run was stopped from outside (Stop, or a fault that isn't ours)."""
        if self.phase not in (None, "done"):
            self._log("stopped", why)
            self.phase = None

    def _enter(self, phase, obs, goal=None, speed=None, note=None, speed_deg=None):
        """Start a phase; with a goal (flange pos, quat) it is an arm move. KEEP_OFFSET moves start from the previous
        move's goal with its correction (continuous: the command doesn't jump)."""
        prev = self.move
        self.phase, self.t_phase = phase, obs.t
        self.note = note or (f"{phase} (try {self.retries + 1})" if self.retries else phase)
        self.move = None
        if goal is not None:
            out = np.clip(goal[0], self.ws[:, 0], self.ws[:, 1]) - goal[0]
            if np.linalg.norm(out) > 1e-6:
                self._fail(f"{phase}: the arm would leave arm.workspace by {1e3 * np.linalg.norm(out):.0f} mm")
            speed, speed_deg = speed or self.s["speed_m_s"], speed_deg or self.s["speed_deg_s"]
            if phase in KEEP_OFFSET and prev is not None:
                self.move = Move(obs.t, prev.goal, goal, speed, speed_deg, self.X, (prev.off_p, prev.off_R), self.at_tool)
            else:
                self.move = Move(obs.t, self.cmd, goal, speed, speed_deg, self.X, at_tool=self.at_tool)
        if phase == "detect":
            self.seen, self.tracker_command, self.fresh_after = [], "init", obs.t + self.s["detect_min_s"]
        elif phase == "relocate":            # the running tracker's poses, from now on
            self.seen, self.fresh_after = [], obs.t
        elif phase == "check":
            self.check_seen = []

    def _fail(self, why):
        self._log("failed", why)
        phase, self.phase = self.phase, None
        raise RunFailed(f"{phase}: {why}" if not why.startswith(phase) else why)

    def _log(self, outcome, why=None):
        if self.runs_file is None or self.previewing:
            return
        rnd = lambda T: None if T is None else np.round(T, 4).tolist()   # noqa: E731
        skill = self.skill["source"] if self.method == "aria" else None
        line = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "method": self.method, "outcome": outcome,
                "duration_s": round(self.t_now - self.t_run, 1), "phase": self.phase, "why": why,
                "retries": self.retries, "misses_mm": getattr(self, "misses", None), "aims": getattr(self, "aims", None), "cube": rnd(self.cube), "box": rnd(self.box), "plan": self.plan, "skill": skill}
        self.runs_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.runs_file, "a") as f:
            f.write(json.dumps(line) + "\n")

    # --- planning ---------------------------------------------------------------------------
    def _flange(self, R, point, obs):
        """Flange (pos, quat) that puts the hand's grasp point (object_in_palm_m) at `point`, palm rotation R, at
        the wrist's measured angle."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, point - R @ self.obj_in_palm
        F = T @ np.linalg.inv(self.robot.flange_to_palm(obs.hand_q[self.robot.wrist_index]))
        return F[:3, 3].copy(), matrix_to_quat(F[:3, :3])

    def _locate(self, obs):
        """Collect poses; when they are steady, plan. Fails after locate_timeout_s."""
        c, b = self._pose(obs, self.cube_i), self._pose(obs, self.box_i)
        fresh = obs.objects is not None and obs.objects.t > self.fresh_after
        if c is not None and b is not None and fresh and (not self.seen or obs.objects.t != self.seen[-1][0]):
            if not self.seen:
                self._enter("locate", obs)
            self.seen.append((obs.objects.t, c, b))
        recent = [x for x in self.seen if x[0] >= self.seen[-1][0] - self.s["locate_s"]]
        why = "the cube or the tray is not tracked"
        if len(recent) >= 5 and recent[-1][0] - self.seen[0][0] >= 0.9 * self.s["locate_s"]:
            C, B = np.array([x[1] for x in recent]), np.array([x[2] for x in recent])
            # at the centres (an axis can wobble: a can's); the tray / bowl against its own limit (steady_tray_mm:
            # the shiny bowl's pose jitters 1-35 mm a frame at fit 0.1-0.4; its median is used)
            spread_c, spread_b = (1e3 * np.ptp(X[:, :3, 3] + X[:, :3, 2] * h, axis=0).max()
                                  for X, h in ((C, self.cube_half), (B, self.box_h / 2)))
            lim_b = self.s.get("steady_tray_mm") or self.s["steady_mm"]
            cube, box = C[-1].copy(), B[-1].copy()
            cube[:3, 3], box[:3, 3] = np.median(C[:, :3, 3], 0), np.median(B[:, :3, 3], 0)
            tilt = np.degrees(np.arccos(np.clip([1.0 if self.round else cube[2, 2], box[2, 2]], -1, 1)))   # a can's axis: unreliable
            under = self._centre(cube)[2] - self.cube_half       # its underside (a can may be tracked upside down)
            if spread_c > self.s["steady_mm"]:
                why = f"the cube is moving ({spread_c:.0f} mm)"
            elif spread_b > lim_b:
                why = f"the tray is moving ({spread_b:.0f} mm)"
            elif tilt.max() > self.s["max_tilt_deg"]:
                why = f"cube or tray not standing flat (tilted {tilt.max():.0f} deg)"
            elif abs(under - box[2, 3]) > self.s["max_height_diff_m"]:
                why = (f"cube and tray are not on the same table ({1e3 * (under - box[2, 3]):.0f} mm): "
                       "Track objects again")
            elif self.s["table_z_m"] is not None and abs(under - self.s["table_z_m"]) > self.s["max_height_diff_m"]:
                why = (f"the cube is tracked {1e3 * (under - self.s['table_z_m']):+.0f} mm from the table: "
                       "Track objects again")
            elif self._in_box(self._centre(cube), box):
                why = "the cube is already in the tray"
            else:
                self.picked = self._centre(cube)                     # as tracked: what the check compares with
                self.cube, self.box = self._on_table(cube, box)
                return self._plan(obs)
        limit = {"detect": "detect_timeout_s", "relocate": "relocate_timeout_s"}.get(self.phase, "locate_timeout_s")
        if obs.t - self.t_phase > self.s[limit]:
            if self.in_place:                    # a retry from where the hand is: back to the start pose, detect there
                return self._back_to_start(obs, why)
            self._fail(why)

    def _back_to_start(self, obs, why):
        self.in_place = False
        if obs.t - self.t_run + self.s["redetect_needs_s"] > self.s["time_limit_s"]:
            self._fail(f"{why}; no time to go back and find the objects again")
        self._enter("back", obs, self._raised(self.cmd), note=f"back ({why})")

    def _on_table(self, cube, box):
        """Both poses standing upright on the table. The tracked cube sometimes sinks into the table (in the lab demos
        it reads ~11 mm below the box), which would send the fingers into it. Table height: table_z_m if measured,
        else the higher of the two undersides (erring upwards). x, y and yaw stay as tracked."""
        z = self.s["table_z_m"]
        z = max(cube[2, 3], box[2, 3]) if z is None else float(z)
        c = self._centre(cube)
        yaw = np.arctan2(cube[1, 0], cube[0, 0])
        cube = np.eye(4)
        cube[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        cube[:3, 3] = [c[0], c[1], z]
        box = box.copy()
        box[2, 3] = max(box[2, 3], z)                         # its rim: never lower than tracked
        return cube, box

    def _in_box(self, p, box):
        return bool(np.all(np.abs((np.linalg.inv(box) @ np.append(p, 1.0))[:2]) < self.box_half))

    def _plan(self, obs):
        """Put the skill on the cube and tray: choose the finger direction and tilt, then the waypoints."""
        if self.task == "pour":
            return self._plan_pour(obs)
        c = self._centre(self.cube)
        self.rim = self.box[2, 3] + self.box_h
        pref = np.deg2rad(self.s["finger_yaw_deg"])
        if self.round:                                            # no faces: the preferred direction, else nearby ones
            yaws = [pref + np.deg2rad(d) for d in range(-180, 180, 15)]
        else:
            yaws = [pref + (pose_yaw(self.cube) + self.yaw_to_face - pref + k * np.pi / 2 + np.pi) % (2 * np.pi) - np.pi
                    for k in range(4)]
        near = sorted((y for y in yaws if abs(y - pref) <= np.deg2rad(self.s["max_yaw_deg"])), key=lambda y: abs(y - pref))
        problems, why = [], None
        for yaw in near:
            for gain in (1.0, 0.75, 0.5, 0.25, 0.0):
                R = palm_rotation(yaw, *(gain * self.tilt))
                P = (self.outline - self.obj_in_palm) @ R.T           # about the grasp point
                why = self._blocked(P, c, R, obs) or self._waypoints(P, c, R, yaw, gain, obs)
                if why is None:
                    return self._go(obs)
            problems.append(f"{np.degrees(yaw):.0f} deg: {why}")
        self._fail("no way to pick the cube here (" + "; ".join(problems) + ")")

    def _plan_pour(self, obs):
        """Put the pour on the can and the bowl: the first grasp / pour turn the arm can follow (pour.py)."""
        c = self._centre(self.cube)
        bowl = self.box[:3, 3].copy()
        start = pose_to_matrix(*self.cmd)
        prefer = None if self.choice is None else (self.choice["d_pour"], self.choice["d_grasp"], self.choice["turn"])
        table, Xi, box = self.cube[2, 3], np.linalg.inv(self.X), {}

        def work():
            try:
                box["out"] = self.planner.plan(c, bowl, table, Xi, start, self.planner.start_joints(start, self.q_home),
                                               prefer)
            except Exception as e:                     # noqa: BLE001: raised again in the policy's tick
                box["err"] = e
        th = threading.Thread(target=work, name="pour-plan", daemon=True)
        self.planning = (th, box)
        self._enter("plan", obs)
        if self.plan_in_thread:
            th.start()
        else:                                          # offline runs (tools/pour_reach.py): no real time passes
            work()
            self._planned(obs)

    def _planned(self, obs):
        """Phase `plan`: when the thread is done, take its plan and go (or fail)."""
        th, box = self.planning
        if th.is_alive():
            if obs.t - self.t_phase > self.pour["plan_timeout_s"]:
                self._fail(f"no plan after {self.pour['plan_timeout_s']} s")
            return
        self.planning = None
        if "err" in box:
            raise box["err"]
        choice, problems = box["out"]
        if choice is None:
            self._fail("no way to pour here (" + "; ".join(problems[:5])
                       + (f"; {len(problems) - 5} more" if len(problems) > 5 else "") + ")")
        self.choice = choice
        self.way = {n: self._flange(R, np.asarray(p), obs) for n, (p, R) in choice["way"].items()}
        self.plan = {"task": "pour", "style": self.planner.style, "d_pour": choice["d_pour"],
                     "d_grasp": choice["d_grasp"], "turn": choice["turn"],
                     "margin_deg": choice["margin_deg"], "tightest": choice["tightest"], "plan_s": choice["plan_s"],
                     "not_used": problems[:8],
                     "waypoints": {n: np.round(np.concatenate(w), 5).tolist() for n, w in self.way.items()}}
        return self._go(obs)

    def _waypoints(self, P, c, R, yaw, gain, obs):
        """The waypoints for this finger direction and tilt (self.way, self.plan), or why there are none."""
        low = min(P[:, 2].min(), -self.cube_half * 1.1)           # lowest of hand and carried cube, about the cube centre
        z = max(self.rim + self.s["carry_clear_m"] - low, c[2] + self.lift_h)
        away = rot_z(yaw) @ self.approach
        start = c + away * (z - c[2]) / away[2]                   # back along the approach, up to the travel height
        drop = (self.box @ np.append(self.in_tray, 1.0))[:3]
        tray = np.linalg.inv(self.box)
        z_drop = max(drop[2], self.box[2, 3] + self.cube_half + self.s["place_floor_m"])
        while z_drop < z:                                         # the demonstrated height, raised until clear
            Q = P + [drop[0], drop[1], z_drop]
            Q = Q[Q[:, 2] < self.rim + self.s["place_clear_m"]]
            walls = np.abs(transform_points(tray, Q)[:, :2]) < self.box_half - self.s["place_wall_m"]
            if np.all(walls) and np.all(Q[:, 2] > self.box[2, 3] + self.s["place_clear_m"]):
                break
            z_drop += 0.005
        points = {"above": start, "aim": c + away * self.s["aim_back_m"], "grasp": c,
                  "lift": [c[0], c[1], z], "over": [drop[0], drop[1], z], "place": [drop[0], drop[1], min(z_drop, z)]}
        way = {n: self._flange(R, np.asarray(p), obs) for n, p in points.items()}
        out = [n for n, (pos, _) in way.items() if np.any(pos < self.ws[:, 0]) or np.any(pos > self.ws[:, 1])]
        if out:
            return f"{', '.join(out)} outside arm.workspace"
        self.way = way
        self.plan = {"finger_yaw_deg": round(float(np.degrees(yaw)), 1), "tilt_used": gain,
                     "place_raised_mm": round(float(1e3 * (points["place"][2] - drop[2]))),
                     "cube_drop_mm": round(float(1e3 * (points["place"][2] - self.cube_half - self.box[2, 3]))),
                     "waypoints": {n: np.round(np.concatenate(w), 5).tolist() for n, w in self.way.items()}}
        return None

    def _go(self, obs):
        """Start moving along the waypoints."""
        above = self.way["above"]
        if self.cmd[0][2] < above[0][2] - 0.01:
            return self._enter("rise", obs, (np.array([*self.cmd[0][:2], above[0][2]]), self.cmd[1]))
        self._enter("above", obs, above)

    def _blocked(self, P, c, R, obs):
        """Why the hand (points P about the cube centre c) cannot grasp there, or None."""
        pts = P + c
        gap = pts[:, 2].min() - self.cube[2, 3]
        if gap < self.s["table_clear_m"]:
            return f"a finger would be {1e3 * gap:.0f} mm above the table"
        low = pts[pts[:, 2] < self.rim + 0.01]
        q = np.abs(transform_points(np.linalg.inv(self.box), low)[:, :2])
        if len(q) and np.any(np.all(q < self.box_half + self.s["box_clear_m"], axis=1)):
            return "the hand would hit the tray"
        pos = self._flange(R, c, obs)[0]
        if np.any(pos < self.ws[:, 0]) or np.any(pos > self.ws[:, 1]):
            return "outside arm.workspace"
        return None

    # --- tick -------------------------------------------------------------------------------
    def act(self, obs):
        t, s = obs.t - self.t_phase, self.s
        self.t_now = obs.t
        if self.move is not None:
            self.cmd = self.move.at(obs.t)
        self.hist = [h for h in self.hist if h[0] > obs.t - s["settled_s"] - 0.2] + [(obs.t, obs.arm_pos.copy(),
                                                                                      quat_normalize(obs.arm_quat))]
        ph = self.phase
        if ph in ("detect", "locate", "relocate"):
            self._locate(obs)
        elif ph == "check":
            self._check(obs, t)
        elif ph == "verify":
            if t > s["verify_s"]:
                self._finish(obs)
        elif ph == "plan":
            self._planned(obs)
        elif ph == "hold":
            if t > self.hold_s:
                self._enter("unpour", obs, self.way["pour_start"], self.pour["speed_m_s"], speed_deg=self.pour["turn_deg_s"])
        elif ph in ("close", "reopen", "release"):
            T = s["close_s"] if ph == "close" else s["open_s"]
            a = min(1.0, t / T)
            if ph == "close":                    # per finger (close_stages): e.g. the thumb first, as a backstop
                a = np.clip((a - self.stage[:, 0]) / (self.stage[:, 1] - self.stage[:, 0]), 0.0, 1.0)
            self.hand_cmd = (1 - a) * self.hand_from + a * self.hand_to
            if t > T + s["settle_s"]:
                if ph == "close":
                    self._enter("lift", obs, self.way["lift"])
                elif ph == "reopen":
                    self._retry(obs)
                elif self.task == "pour":                 # back out the way it came: the fingers are around the can
                    self._enter("retreat", obs, self.way["retreat"])
                else:
                    self._enter("retreat", obs, self._raised(self.cmd))
        elif ph != "done" and self._arrived(obs, t):
            self._next(obs)
        grip = float(np.degrees(np.abs(self.hand_cmd - obs.hand_q)[1:]).mean())   # fingers held off by the cube
        self.debug = {"arm_pos": self.cmd[0], "arm_quat": self.cmd[1], "phase": float(PHASES.index(self.phase))}
        corr = 0.0 if self.move is None else float(1e3 * np.linalg.norm(self.move.off_p))
        if self.move is not None:
            self.debug["tool_err_mm"] = 1e3 * self.move.error(obs.arm_pos, obs.arm_quat)[0]
        info = {"phase": float(PHASES.index(self.phase)), "retries": float(self.retries), "hand_err_deg": grip,
                "arm_correction_mm": corr, "tool_err_mm": float(self.debug.get("tool_err_mm", 0.0)),
                "arm_err_mm": float(1e3 * np.linalg.norm(obs.arm_pos - self.cmd[0]))}
        return Action(hand_q=self.hand_cmd.copy(), arm_pos=self.cmd[0].copy(), arm_quat=self.cmd[1].copy(), info=info)

    def _raised(self, pose):
        """Straight up by retreat_m (no higher than the workspace)."""
        pos = pose[0].copy()
        pos[2] = min(pos[2] + self.s["retreat_m"], self.ws[2, 1])
        return pos, pose[1]

    def _arrived(self, obs, t):
        m = self.move
        if t < m.T:
            return False
        if self.previewing:
            return True
        s, precise = self.s, self.phase in PRECISE
        tilt = self.phase in ("pour", "unpour")                   # a big turn: the arm settles further off
        if precise:                                               # at the grasp point
            dist, ang = m.error(obs.arm_pos, obs.arm_quat)
        else:                                                     # roughly there: at the flange
            dist, ang = float(np.linalg.norm(obs.arm_pos - m.goal[0])), rot_deg(obs.arm_quat, m.goal[1])
        tol_m, tol_deg = ((self.pour["reach_tol_m"], self.pour["reach_tol_deg"]) if tilt else
                          (self.pour["to_pour_tol_m"], self.pour["to_pour_tol_deg"]) if self.phase == "to_pour" else
                          (s["place_tol_m"], s["place_tol_deg"]) if self.phase in ("transport", "place") else
                          (s["precise_tol_m"], s["precise_tol_deg"]) if precise else (s["reach_tol_m"], s["reach_tol_deg"]))
        if tilt and t > m.T + s["step_timeout_s"]:
            # not worth stopping for: the can is tilted over the bowl, a stop would leave it so (the arm keeps its
            # last target). On to hold / return, logged.
            self.aims.append({"phase": self.phase, "short_mm": round(1e3 * dist, 1), "short_deg": round(ang, 1)})
            self.note = f"{self.phase} ({1e3 * dist:.0f} mm / {ang:.0f} deg short, carried on)"
            return True
        if dist < tol_m and ang < tol_deg:
            if precise:
                self.aims.append({"phase": self.phase, "corrections": m.n_corr, "s": round(t - m.T, 1),
                                  "err_mm": round(1e3 * dist, 1), "err_deg": round(ang, 1),
                                  "offset_mm": round(float(1e3 * np.linalg.norm(m.off_p)), 1),
                                  "offset_deg": round(rot_deg(matrix_to_quat(m.off_R), np.array([0, 0, 0, 1.0])), 1)})
            return True
        # corrected only once the arm has settled (it lags 1-2 s behind its command; corrections before that overshoot)
        if precise and obs.t - m.t_corr >= s["correct_every_s"] and self._settled(obs):
            m.correct(obs.t, obs.arm_pos, obs.arm_quat, s["correct_gain"], s["max_correction_m"],
                      np.deg2rad(s["max_correction_deg"]))
        if t > m.T + s["precise_timeout_s" if precise else "step_timeout_s"]:
            if self.task == "pour" and self.phase == "put_down" and dist < self.pour["put_down_tol_m"]:
                # the can stands on the table and stops the hand short of a target just above it: let go
                self.aims.append({"phase": self.phase, "short_mm": round(1e3 * dist, 1), "short_deg": round(ang, 1)})
                self.note = f"put_down ({1e3 * dist:.0f} mm short: on the table)"
                return True
            self._fail(f"{self.phase}: the hand stopped {1e3 * dist:.0f} mm / {ang:.0f} deg from its target "
                       f"({m.n_corr} corrections)")
        return False

    def _settled(self, obs):
        """The measured flange has moved less than settled_mm / settled_deg over the last settled_s."""
        s = self.s
        old = [h for h in self.hist if h[0] <= obs.t - s["settled_s"]]
        if not old:
            return False
        rec = [h for h in self.hist if h[0] >= old[-1][0]]
        return (max(np.linalg.norm(h[1] - obs.arm_pos) for h in rec) < 1e-3 * s["settled_mm"]
                and max(rot_deg(h[2], obs.arm_quat) for h in rec) < s["settled_deg"])

    def _grip(self, phase, obs, posture):
        self.hand_from, self.hand_to = self.hand_cmd, self.post[posture]
        self._enter(phase, obs)

    def _next(self, obs):
        ph, s = self.phase, self.s
        if ph == "rise":
            self._enter("above", obs, self.way["above"])
        elif ph == "above":
            self._enter("aim", obs, self.way["aim"], s["aim_m_s"] or s["slow_m_s"])
        elif ph == "aim":
            self._enter("descend", obs, self.way["grasp"], s["descend_m_s"] or s["slow_m_s"])
        elif ph == "descend":
            self._grip("close", obs, "squeeze")
        elif ph == "lift":
            if self.previewing or self.method == "fixed" or not s["check_lift"]:
                self._carry(obs)
            else:
                self._enter("check", obs)
        elif ph == "to_pour":
            self._enter("pour", obs, self.way["pour_peak"], self.pour["speed_m_s"], speed_deg=self.pour["turn_deg_s"])
        elif ph == "pour":
            self._enter("hold", obs)
        elif ph == "unpour":
            self._enter("return", obs, self.way["over"])
        elif ph == "return":
            self._enter("put_down", obs, self.way["put_down"], s["slow_m_s"])
        elif ph == "put_down":
            self._grip("release", obs, "open")
        elif ph == "back":
            if self.move.goal is not self.start_pose:
                self._enter("back", obs, self.start_pose)
            else:
                self._enter("detect", obs)
        elif ph == "transport":
            self._enter("place", obs, self.way["place"], s["place_m_s"] or s["slow_m_s"])
        elif ph == "place":
            self._grip("release", obs, "open")
        elif ph == "retreat":
            self._enter("verify", obs)

    def _check(self, obs, t):
        """At the top of the lift: is the cube still standing where it was picked? (see the module docstring)"""
        s = self.s
        T = self._pose(obs, self.cube_i)
        if T is not None and obs.objects.t > self.t_phase:
            self.check_seen.append(self._centre(T))
        if t < s["check_s"]:
            return
        if not self.check_seen:
            return self._carry(obs, "(cube not tracked at the check)")
        d = np.median(self.check_seen, axis=0) - self.picked
        if self.task == "pour" and d[2] <= -s["miss_height_m"]:
            # lower than it stood: knocked over (a can on its side; 2026-12-13 one was poured and put back "held"
            # this way). It can't be picked from the side lying down: stop.
            self._fail(f"check: the can fell over (tracked {-1e3 * d[2]:.0f} mm lower than it stood)")
        if abs(d[2]) >= s["miss_height_m"]:
            return self._carry(obs)
        self.misses.append(round(float(1e3 * np.linalg.norm(d[:2]))))     # mm the tracked cube is from where it was
        if self.retries >= s["max_retries"]:
            self._fail(f"check: the cube stayed on the table ({self.retries + 1} tries)")
        need = s["redetect_needs_s" if self.misses[-1] > 1e3 * s["retrack_m"] else "retry_needs_s"]
        if obs.t - self.t_run + need > s["time_limit_s"]:
            self._fail("check: the cube stayed on the table, no time for another try")
        self._grip("reopen", obs, "open")
        self.note = "reopen (the cube stayed on the table)"

    def _carry(self, obs, why=None):
        """Held: on to the tray (place) or the bowl (pour)."""
        phase, goal = ("to_pour", "pour_start") if self.task == "pour" else ("transport", "over")
        self._enter(phase, obs, self.way[goal], note=f"{phase} {why}" if why else None)

    def _retry(self, obs):
        """After a miss, hand open above the cube: plan again from here (module docstring, `check`)."""
        self.retries, self.in_place = self.retries + 1, True
        if self.misses[-1] > 1e3 * self.s["retrack_m"]:
            self._enter("detect", obs, note=f"detect (try {self.retries + 1}: tracked cube {self.misses[-1]} mm "
                                            "from where it was picked)")
        else:
            self._enter("relocate", obs)

    def _finish(self, obs):
        if self.task == "pour":
            return self._finish_pour(obs)
        T = self._pose(obs, self.cube_i)
        inside = T is not None and self.box is not None and self._in_box(self._centre(T), self.box)
        outcome = ("preview" if self.previewing else "waypoints replayed" if self.method == "fixed" else
                   "cube in the tray" if inside else "cube not seen in the tray")
        self._log(outcome)
        self._enter("done", obs, note=f"done: {outcome}")
        self.finished = True

    def _finish_pour(self, obs):
        """Is the can standing where it was picked (within pour.verify_m, its centre at its standing height)?"""
        T = self._pose(obs, self.cube_i)
        if self.previewing:
            outcome = "preview"
        elif T is None:
            outcome = "can not seen at the end"
        else:
            c, want = self._centre(T), self._centre(self.cube)
            dxy, dz = np.linalg.norm(c[:2] - want[:2]), c[2] - want[2]
            outcome = (f"can back on the table ({1e3 * dxy:.0f} mm from where it was)"
                       if dxy < self.pour["verify_m"] and abs(dz) < self.s["max_height_diff_m"]
                       else f"can not where it was put ({1e3 * dxy:.0f} mm away, {1e3 * dz:+.0f} mm in height)")
        self._log(outcome)
        self._enter("done", obs, note=f"done: {outcome}")
        self.finished = True
