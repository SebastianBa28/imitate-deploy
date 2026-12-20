"""The pour for ScriptedPickPolicy (policy.scripted.task: pour): pick a can from the side, tilt it over a bowl as one
Aria demonstration did, put it back where it stood.

The skill (config/skill_pour.yaml, tools/extract_skill.py --pour) is in the frame B of the demonstration: origin = the
bowl's centre on the table, z up, x = from the bowl towards the can where it is picked. It gives the palm's orientation
at the grasp, the approach direction, the lift height, and the can's centre + the palm's orientation where the pour
starts and at its peak. The robot puts B on the bowl and the can where they are now.

The can is round and the bowl is round, so two turns about the vertical are free, and the planner uses them when the
demonstration as it is doesn't fit the arm (`variants`, tried in order, the demonstration first):
  d_grasp  the grasp (palm orientation and approach) turned about the can: the hand comes at it from another side
  d_pour   the pour (where the can is tilted and how) turned about the bowl: poured from another side of the bowl
A variant fits if, along the whole path (straight moves of the hand's grasp point = the can's centre, the palm's
rotation slerped, as ScriptedPickPolicy moves), the flange stays in arm.workspace, the fingers and the can stay clear of
the table and the bowl, and the Panda can follow it (IK, one sample after the other from the arm's start pose) with
every joint at least min_margin_deg from its limit (at least max_correction_deg: the precise moves' corrections turn
the commanded pose that much off the planned one). Not checked: the arm's links against the table.

Numbers: tool points are the can's centre (the hand's grasp point, scripted_grasp*.yaml object_in_palm_m).

pour.style:
  demo   the demonstrated pour as it is: from the demo's pour start to its peak (can centre + palm orientation), a
         straight move of the can's centre with the palm slerped. The human turns the forearm, about an axis near
         the fingers; the robot's own roll (joint 7) is 66 deg off that (L bracket + the fixed ORCA wrist), so the arm
         carries the hand round a circle (the flange travels ~38 cm, the elbow swings across; 2026-12-13).
  wrist  the can tilted the robot's own way: at the pour start the can stands upright at the demo's start point,
         the hand turned round it (`turn` 0 / 1: the two ways) so that joint 7's axis lies across the line from the
         can to the bowl; the pour turns the palm about that axis (what a joint-7 roll alone would do), tipping the
         can's top towards the bowl by the demo's tilt at its peak, while its centre moves straight to where the
         mouth ends where the demo's was (skill pour.mouth_m). Not a roll with the flange held still: joint 7 is
         ~19 cm from the grasp point, so that would swing the can on a 19 cm arc (below the table or past the bowl).
"""
import time

import numpy as np

from kinematics.arm_kinematics import Panda
from kinematics.transforms import matrix_to_quat, quat_to_matrix

# Panda joint limits (rad), as in tools/scripted_dryrun.py
J_LO = np.deg2rad([-166, -101, -166, -176, -166, -1, -166])
J_HI = np.deg2rad([166, 101, 166, -4, 166, 215, 166])
HOLDING = ("lift", "check", "to_pour", "pour", "hold", "unpour", "return", "put_down")


def rot_z(a):
    return np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])


def _slerp_R(R0, R1, a):
    q0, q1 = matrix_to_quat(R0), matrix_to_quat(R1)
    d = float(q0 @ q1)
    if d < 0:
        q1, d = -q1, -d
    if d > 0.9995:
        q = q0 + a * (q1 - q0)
    else:
        th = np.arccos(d)
        q = (np.sin((1 - a) * th) * q0 + np.sin(a * th) * q1) / np.sin(th)
    return quat_to_matrix(q / np.linalg.norm(q))


def axis_rot(a, ang):
    """Rotation by `ang` (rad) about the unit axis a."""
    a = np.asarray(a, dtype=np.float64) / np.linalg.norm(a)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(ang) * K + (1 - np.cos(ang)) * K @ K


def _rot_deg(R0, R1):
    return float(np.degrees(np.arccos(np.clip((np.trace(R0.T @ R1) - 1) / 2, -1, 1))))


class ArmIK:
    """Panda IK by bounded least squares, from a nearby joint vector (the previous sample)."""

    def __init__(self):
        self.arm = Panda()

    def reached(self, q, T):
        A = self.arm.fk(q)
        return np.linalg.norm(A[:3, 3] - T[:3, 3]) < 0.004 and np.abs(A[:3, :3] - T[:3, :3]).max() < 0.03

    def solve(self, T, q):
        from scipy.optimize import least_squares

        def err(x):
            A = self.arm.fk(x)
            return np.r_[10 * (A[:3, 3] - T[:3, 3]), (A[:3, :3] - T[:3, :3]).ravel(), 2e-3 * (x - q)]
        q0 = np.clip(q, J_LO + 1e-3, J_HI - 1e-3)
        x = least_squares(err, q0, bounds=(J_LO, J_HI), max_nfev=60).x
        if not self.reached(x, T):
            x = least_squares(err, q0, bounds=(J_LO, J_HI), max_nfev=400).x
        return x, self.reached(x, T)


class PourPlanner:
    def __init__(self, skill, pc, s, ws, can_mesh, bowl_mesh, outline_open, outline_closed):
        """skill: config/skill_pour.yaml; pc: policy.scripted.pour; s: policy.scripted; ws: (3, 2) arm.workspace;
        can_mesh, bowl_mesh: their slot points (mesh frame: standing on z = 0, centred); outlines: hand points about
        the grasp point (palm frame), open and closed."""
        self.k, self.pc, self.s, self.ws = skill, pc, s, ws
        self.half = float(can_mesh[:, 2].max()) / 2
        self.can_r = float(np.linalg.norm(can_mesh[:, :2], axis=1).max())
        self.bowl_r = float(np.linalg.norm(bowl_mesh[:, :2], axis=1).max())
        self.bowl_h = float(bowl_mesh[:, 2].max())
        self.open, self.closed = outline_open, outline_closed
        self.R_g = np.asarray(skill["grasp"]["palm_R"], dtype=np.float64)
        self.can_axis_in_palm = self.R_g.T @ [0, 0, 1.0]          # the can stands upright at the grasp
        away = np.asarray(skill["grasp"]["approach_dir"], dtype=np.float64)
        lo = np.deg2rad(pc["min_approach_deg"])                     # at least this steep
        side = np.linalg.norm(away[:2])
        if np.arctan2(away[2], side) < lo:
            away[:2] *= np.cos(lo) / max(side, 1e-9)
            away[2] = np.sin(lo)
        self.away = away / np.linalg.norm(away)
        self.variants = [tuple(map(float, v)) for v in pc["variants"]]
        a = np.linspace(0, 2 * np.pi, 12, endpoint=False)
        ring = np.c_[self.can_r * np.cos(a), self.can_r * np.sin(a), np.zeros_like(a)]
        self.can_pts = np.concatenate([ring + [0, 0, z] for z in (-self.half, 0, self.half)])
        self.ik = ArmIK()
        self.style = pc.get("style", "demo")
        if self.style not in ("demo", "wrist"):
            raise ValueError(f"policy.scripted.pour.style must be demo or wrist, not {self.style!r}")
        R_k = np.asarray(skill["pour"]["peak"]["palm_R"], dtype=np.float64)
        self.tilt = float(np.arccos(np.clip((R_k @ self.can_axis_in_palm)[2], -1, 1)))   # the demo's, from the palm
        self.mouth = np.asarray(skill["pour"]["mouth_m"], dtype=np.float64)              # B frame
        self.turns = (0, 1) if self.style == "wrist" else (0,)

    def _wrist_pour(self, Xi, turn):
        """(pour_start, pour_peak) tool poses in B: see `wrist`."""
        a_palm = Xi[:3, 2]                                         # joint 7's axis in the palm frame
        a0 = self.R_g @ a_palm
        psi = (np.pi / 2 if turn == 0 else -np.pi / 2) - np.arctan2(a0[1], a0[0])
        R_s = rot_z(psi) @ self.R_g                                # can upright, joint 7's axis across x
        a = R_s @ a_palm
        phi = None
        for ang in np.deg2rad(np.arange(1.0, 176.0, 0.5)):         # the smallest roll that tilts it enough, ...
            for sgn in (1.0, -1.0):
                up = axis_rot(a, sgn * ang) @ [0, 0, 1.0]
                if up[0] < 0 and np.arccos(np.clip(up[2], -1, 1)) >= self.tilt:   # ... towards the bowl (-x)
                    phi = sgn * ang
                    break
            if phi is not None:
                break
        if phi is None:
            return None
        R_k = axis_rot(a, phi) @ R_s
        t_k = self.mouth - (R_k @ self.can_axis_in_palm) * self.half
        t_s = np.asarray(self.k["pour"]["start"]["can_m"], dtype=np.float64)
        return (t_s, R_s), (t_k, R_k)

    # --- geometry -----------------------------------------------------------------------------
    def waypoints(self, pick, bowl, d_pour, d_grasp, Xi=None, turn=0):
        """Tool poses {name: (point, R)} for the can's centre `pick` (standing) and the bowl's centre on the table
        `bowl` (base frame), the grasp turned d_grasp and the pour d_pour (deg) about the vertical; the approach
        direction (base frame, unit, from the can outwards). Style wrist: Xi = tool -> flange, turn = which way round
        the can. None if there is no such pour."""
        k, pc, s = self.k, self.pc, self.s
        th = np.arctan2(pick[1] - bowl[1], pick[0] - bowl[0])
        Rg, Rp = rot_z(th + np.deg2rad(d_grasp)), rot_z(th + np.deg2rad(d_pour))
        R_g = Rg @ self.R_g
        away = Rg @ self.away
        up = np.array([0, 0, 1.0])
        st, pk = k["pour"]["start"], k["pour"]["peak"]
        lift = pick + up * k["lift"]["height_m"]
        down = pick + up * pc["put_down_clear_m"]
        way = {"above": (pick + away * pc["approach_m"], R_g), "aim": (pick + away * s["aim_back_m"], R_g),
               "grasp": (pick, R_g), "lift": (lift, R_g),
               "pour_start": (bowl + Rp @ st["can_m"], Rp @ np.asarray(st["palm_R"])),
               "pour_peak": (bowl + Rp @ pk["can_m"], Rp @ np.asarray(pk["palm_R"])),
               "over": (lift, R_g), "put_down": (down, R_g), "retreat": (down + away * s["retreat_m"], R_g)}
        if self.style == "demo":
            return way, away
        w = self._wrist_pour(Xi, turn)
        if w is None:
            return None
        (t_s, R_s), (t_k, R_k) = w
        way["pour_start"], way["pour_peak"] = (bowl + Rp @ t_s, Rp @ R_s), (bowl + Rp @ t_k, Rp @ R_k)
        return way, away

    ROUTE = (("above", "above"), ("aim", "aim"), ("grasp", "descend"), ("lift", "lift"), ("pour_start", "to_pour"),
             ("pour_peak", "pour"), ("pour_start", "unpour"), ("over", "return"), ("put_down", "put_down"),
             ("retreat", "retreat"))

    def samples(self, start, way, step_m=0.03, step_deg=8.0):
        """(phase, point, R) along the route from the tool pose `start` (point, R)."""
        out, (p0, R0) = [], start
        for name, phase in self.ROUTE:
            p1, R1 = way[name]
            n = max(1, int(np.ceil(max(np.linalg.norm(p1 - p0) / step_m, _rot_deg(R0, R1) / step_deg))))
            for i in range(1, n + 1):
                a = i / n
                out.append((phase, p0 + a * (p1 - p0), _slerp_R(R0, R1, a)))
            p0, R0 = p1, R1
        return out

    def clear(self, phase, p, R, Xi, bowl, table):
        """Why the tool pose (p, R) is not possible (workspace, table, bowl), or None."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, p
        F = T @ Xi
        if np.any(F[:3, 3] < self.ws[:, 0] - 1e-6) or np.any(F[:3, 3] > self.ws[:, 1] + 1e-6):
            return f"{phase}: the flange would leave arm.workspace"
        holding = phase in HOLDING
        H = (self.closed if holding else self.open) @ R.T + p
        if H[:, 2].min() < table + self.s["table_clear_m"]:
            return f"{phase}: a finger {1e3 * (H[:, 2].min() - table):.0f} mm above the table"
        pts = [("hand", H)]
        if holding:
            C = self.can_pts @ _frame(R @ self.can_axis_in_palm).T + p
            if phase not in ("lift", "put_down") and C[:, 2].min() < table + self.pc["can_clear_m"]:
                return f"{phase}: the can would touch the table"
            pts.append(("can", C))
        clear = self.pc["bowl_clear_m"]
        for what, P in pts:
            near = np.linalg.norm(P[:, :2] - bowl[:2], axis=1) < self.bowl_r + clear
            if np.any(near & (P[:, 2] < table + self.bowl_h + clear)):
                return f"{phase}: the {what} would hit the bowl"
        return None

    # --- the search ---------------------------------------------------------------------------
    def plan(self, pick, bowl, table, Xi, start_flange, q_start, prefer=None):
        """-> (choice, problems). choice = {d_pour, d_grasp, margin_deg, way, away, ...} of the first variant that
        fits (`prefer` first, then `variants` in order), None if none does; problems = why the others don't."""
        t0 = time.perf_counter()
        start = start_flange @ np.linalg.inv(Xi)
        start = (start[:3, 3], start[:3, :3])
        allv = [(dp, dg, t) for dp, dg in self.variants for t in self.turns]
        order = ([prefer] if prefer in allv else []) + [v for v in allv if v != prefer]
        problems, cheap_ok = [], []
        for dp, dg, turn in order:                                 # the cheap checks first, for every variant
            name = f"{dp:+.0f}/{dg:+.0f}" + (f" turn {turn}" if self.style == "wrist" else "")
            w = self.waypoints(pick, bowl, dp, dg, Xi, turn)
            if w is None:
                problems.append(f"{name}: no roll tilts the can enough")
                continue
            way, away = w
            path = self.samples(start, way)
            why = next((w for w in (self.clear(ph, p, R, Xi, bowl, table) for ph, p, R in path) if w), None)
            if why:
                problems.append(f"{name}: {why}")
            else:
                cheap_ok.append((dp, dg, turn, name, way, away, path))
        for dp, dg, turn, name, way, away, path in cheap_ok:  # then the arm, in order
            q, margin, worst, why = q_start.copy(), 1e9, None, None
            for phase, p, R in path:
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = R, p
                F = T @ Xi
                q, ok = self.ik.solve(F, q)
                if not ok:
                    lim = np.degrees(np.minimum(q - J_LO, J_HI - q))
                    at = ", ".join(f"j{i + 1}" for i in np.where(lim < 2)[0])
                    why = f"{phase}: the arm cannot follow" + (f" ({at} at the limit)" if at else "")
                    break
                m = np.degrees(np.minimum(q - J_LO, J_HI - q))
                if m.min() < margin:
                    margin, worst = float(m.min()), f"{phase} j{int(np.argmin(m)) + 1}"
                if margin < self.pc["min_margin_deg"]:
                    why = f"{phase}: joint {worst.split()[-1]} within {self.pc['min_margin_deg']} deg of its limit"
                    break
            if why:
                problems.append(f"{name}: {why}")
                continue
            return {"d_pour": dp, "d_grasp": dg, "turn": turn, "margin_deg": round(margin, 1),
                    "tightest": worst, "way": way, "away": away, "plan_s": round(time.perf_counter() - t0, 2)}, problems
        return None, problems

    def start_joints(self, flange, q_home):
        """Joints for the measured start flange pose, from the home joints (arm.home's)."""
        q, ok = self.ik.solve(flange, q_home)
        return q if ok else q_home


def _frame(z):
    z = z / np.linalg.norm(z)
    x = np.cross([0, 1.0, 0], z) if abs(z[1]) < 0.9 else np.cross([1.0, 0, 0], z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])
