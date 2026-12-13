"""The trained point-track policy as a policy_node plugin.

Each tick (policy.hz, 10 = the rate the training data was tracked at):
  robot keypoints   = arm pose + measured joints -> FK (kinematics.hand_points.RobotHand.keypoints), in the
                      robot base frame, optionally sized like a human hand (policy.hand_scale). Always the measured
                      hand, never the commanded targets, so the model sees where the hand really is.
  object points     = the tracker's points (Observation.objects). policy.model.object_slots: ordered = all of them,
                      in the tracker's order (the FoundationPose tracker's fixed mesh slots, 200 cube + 300 tray: the
                      layout the Dec 10 fingertip policies were trained on); random = n_obj_points picked at Start
                      among the valid ones (the CoTracker models). Missing ones forward-filled with their last
                      position (the model never saw NaN).
  model             = the last t_in ticks of both -> t_out future keypoints (deploy/policies/core.py)
  target            = policy.chunk.mode: player = play `execute` steps of each plan, anchored to the current
                      keypoints over `anchor` steps, the next plan cross-faded over `cross` steps (chunking.ChunkPlayer;
                      the fingertip policies' closed-loop setting 5/5/3); ensemble = every chunk of the last
                      window_s blended at t + lookahead_s (chunking.TemporalEnsembler); with chunk.time_scale s the
                      plans play s times slower, and window_s, k, ramp_s and replan_every count in plan time
                      (scaled by s); lookahead_s stays in real seconds
  safety            = fingertip targets kept at least policy.safety.tip_floor_z (base frame z, m) high
  command (8 keypoints) = palm pose from the palm triangle (wrist + knuckles) -> flange pose through
                      arm.T_flange_mount at the measured wrist angle; ORCA wrist fixed at retarget.wrist_deg;
                      fingertips -> HandIK in that palm frame (RobotHand.solve).
  command (5 fingertips) = RobotHand.solve_tips: the palm follows the fingertip targets (Kabsch fit of the hand's
                      fingertips onto them, rotation limited to retarget.tips_max_rot_deg per tick), the fingers
                      solved in that palm frame; the arm moves (deploy_fingertip_policies.md section 5, option A).
                      retarget.fingers: human = the fingers by kinematics.retarget.HumanToOrca (from the
                      retarget/human-to-orca branch: human ranges, rest/smoothness pulls, thumb prior + curl);
                      plain = HandIK on the tips alone. hand_scale.file = the fitted human hand (knuckle-anchored
                      HandScaler): the model sees human-sized fingertips, targets are scaled back to the ORCA.
  command (3 palm points + grasp) = palm + grasp policies (policy.model.keypoints: palm, grasp: true; imitate-il
                      aina_fit.py IL_HANDS=palm IL_GRASP=1): RobotHand.solve_palm puts the palm on the predicted
                      triangle (flange as for 8 keypoints, wrist fixed); the fingers are not predicted but follow the
                      grasp flag: its probability goes through the same chunk executor as the points (so it is read
                      at the same plan step, optionally policy.grasp.lead_steps ahead), a hysteresis (close_above / open_below)
                      decides closing vs opening, and a grip value ramps 0..1 over close_s / open_s between the
                      open and closed postures (policy.grasp). The flag is the training data's: 1 from the closing
                      onset to the last frame before the opening starts (imitate-data grasp_source: hand).
                      policy.grasp.pre_offset: a fixed base-frame shift of the target that fades in as the flag's
                      probability rises from from_p to close_above (hand fully open), is held while closing and fades
                      out over fade_s once the hand is closed (corrects a constant palm-to-cube error at the grasp).
  grasp phases      = policy.carry: a pre-grasp detector on the cube points (fingertip centre within
                      pregrasp_centre_m of the cube centre and >= 3 tips within pregrasp_surface_m of its surface,
                      for pregrasp_ticks ticks; as in the closed-loop tests). attach: true = from then on the cube
                      points move rigidly with the palm (the data pipeline attaches the cube to the hand while
                      carried) until released (cube over the tray and the fingertips opened). Off by default.
                      carry.trigger: grasp = the grasp flag (hand fully closed) starts the carry instead of the
                      pre-grasp detector (palm + grasp policies).
  grasp state in    = Dec 13 grasp_input models (deploy_changes_2026-12-13.md): every prediction also gets the hand's
                      grasp state, 1 while the flag is closing/closed (g_closing), else 0 (0 at Start); policy.grasp.
                      state_input: unknown feeds 2 (the state hidden, as for 30 % of the training samples) instead.
  done flag         = Dec 13 done-head models: the done probability goes through the chunk executor like the grasp
                      flag; the run ends (`finished`; policy_node then holds or homes, policy.done.then) once it stays
                      >= policy.done.above for policy.done.ticks ticks AND the cube centre is inside the tray's xy
                      footprint AND the hand is open (each condition switchable). policy.done.enabled: false = only
                      report done_p.
policy_node then applies its usual clamps (hand ROMs, arm workspace).

The model's frame must be the robot base frame (policy.model.frame: robot); a fixed T_model_base can be given
for experiments.
"""
import time
from collections import deque

import numpy as np

from deploy.policies.base import Action, Policy
from deploy.policies.chunking import ChunkPlayer, TemporalEnsembler
from kinematics import hand
from kinematics.hand_ik import HandIK
from kinematics.hand_points import PALM, HandScaler, RobotHand, keypoint_indices, transform_points


def _posture(spec, default):
    """policy.grasp open / closed: joint name -> degrees (missing joints from hand.NEUTRAL_DEG) -> (17,) rad."""
    if spec is None:
        return np.asarray(default, dtype=np.float64).copy()
    unknown = set(spec) - set(hand.JOINT_NAMES)
    if unknown:
        raise ValueError(f"policy.grasp posture: unknown joints {sorted(unknown)}")
    q = hand.NEUTRAL_RAD.copy()
    for name, deg in spec.items():
        q[hand.JOINT_NAMES.index(name)] = np.deg2rad(float(deg))
    return hand.clamp_rad(q)


class PointTrackPolicy(Policy):
    needs_object_points = True

    def __init__(self, checkpoint, conf, core=None):
        super().__init__(checkpoint, conf)
        pc = conf["policy"]
        mc = pc.get("model") or {}
        if not pc.get("uses_arm", True):
            raise ValueError("PointTrackPolicy needs the arm pose (policy.uses_arm: true): keypoints are in the robot frame")
        self.idx = list(keypoint_indices(mc.get("keypoints", 8)))   # indices into the 8 keypoints
        self.k = len(self.idx)
        self.palm_only = tuple(self.idx) == PALM
        if self.idx not in (list(range(8)), list(range(5))) and not self.palm_only:
            raise ValueError(f"policy.model.keypoints {self.idx}: 8, 5 (fingertips) or palm (wrist + knuckles)")
        self.grasp = bool(mc.get("grasp", False))
        if self.palm_only and not self.grasp:
            raise ValueError("policy.model.keypoints palm needs a grasp head (policy.model.grasp: true): "
                             "nothing would move the fingers")
        self.t_in = int(mc.get("t_in", 10))
        self.t_out = int(mc.get("t_out", 30))
        self.n_obj = int(mc.get("n_obj_points", 500))
        self.seed = int(mc.get("seed", 0))
        self.object_slots = mc.get("object_slots", "random")
        if self.object_slots not in ("ordered", "random"):
            raise ValueError(f"policy.model.object_slots {self.object_slots!r}: ordered or random")
        frame = mc.get("frame", "robot")
        if frame != "robot":
            raise ValueError(f"policy.model.frame {frame!r}: only 'robot' is supported (retrain on --robot-frame data)")
        T = mc.get("T_model_base")
        self.T_model_base = np.eye(4) if T is None else np.asarray(T, dtype=np.float64)
        self.T_base_model = np.linalg.inv(self.T_model_base)
        self.min_valid = [int(v) for v in pc.get("min_valid", [1])]
        self.n_points = [int(n) for n in (conf.get("vision") or {}).get("n_points", [])]
        if core is None:
            if not checkpoint and not mc.get("allow_random_weights"):
                raise ValueError("policy.checkpoint is not set: PointTrackPolicy would run random weights "
                                 "(set policy.model.allow_random_weights: true for plumbing tests only, never on the real robot)")
            from deploy.policies.core import PolicyCore   # torch only when the real model is used
            core = PolicyCore(mc, checkpoint, mc.get("device"))
        self.core = core
        hs = pc.get("hand_scale") or {}
        rc = pc.get("retarget") or {}
        if hs.get("file"):        # fitted human hand (retarget branch): s_palm, s_finger, knuckles_human
            from deploy import config as cfg
            scaler = HandScaler.load(cfg.resolve(hs["file"]))
        else:
            scaler = HandScaler(hs.get("s_palm", 1.0), hs.get("s_finger", [1.0] * 5), knuckles_human=hs.get("knuckles_human"))
        self.human_scale = not scaler.identity
        self.robot = RobotHand(conf["arm"]["T_flange_mount"], scaler=scaler,
                               ik=HandIK(posture_weight=rc.get("ik_posture_weight", 0.0)),
                               wrist_q=np.deg2rad(rc.get("wrist_deg", hand.NEUTRAL_DEG["wrist"])))
        # fingers: human = kinematics.retarget.HumanToOrca (human ranges, rest/smoothness pulls, thumb prior + curl;
        # 5-fingertip models only); plain = HandIK on the fingertips alone
        self.fingers = rc.get("fingers", "plain")
        if self.fingers not in ("human", "plain"):
            raise ValueError(f"policy.retarget.fingers {self.fingers!r}: human or plain")
        self.h2o = None
        if self.fingers == "human" and self.k < 8:
            from deploy import config as cfg
            from kinematics.retarget import HumanToOrca, ThumbCurl, ThumbPrior, Weights
            wc = dict(rc.get("weights") or {})
            prior = ThumbPrior.load(cfg.resolve(rc["thumb_prior"])) if rc.get("thumb_prior") else None
            curl = ThumbCurl(**rc["thumb_curl"]) if isinstance(rc.get("thumb_curl"), dict) else \
                (ThumbCurl() if rc.get("thumb_curl", True) else None)
            self.h2o = HumanToOrca(scaler, Weights(**wc), human_rom=bool(rc.get("human_rom", True)),
                                   thumb_prior=prior, thumb_curl=curl)
        rot = rc.get("tips_max_rot_deg", 5.0)
        self.tips_max_rot = None if rot is None else np.deg2rad(float(rot))
        self.tips_iters = int(rc.get("tips_iters", 2))
        sc = pc.get("safety") or {}
        self.tip_floor_z = None if sc.get("tip_floor_z") is None else float(sc["tip_floor_z"])
        cc = pc.get("chunk") or {}
        self.dt = 1.0 / float(pc["hz"])
        self.mode = cc.get("mode", "ensemble")
        if self.mode not in ("ensemble", "player"):
            raise ValueError(f"policy.chunk.mode {self.mode!r}: ensemble or player")
        self.lookahead = float(cc.get("lookahead_s", self.dt))
        self.ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5), cc.get("ramp_s", 0.0))
        # ensemble: a new chunk every replan_every plan steps (= replan_every * time_scale ticks; 1 = every step); in
        # between the target keeps coming from the chunks already predicted (same blending, same lookahead), while
        # the history still records every tick
        self.replan_every = max(1, int(cc.get("replan_every", 1)))
        # ensemble: plans played time_scale times slower (each step lasts dt * time_scale), starting from the keypoints
        # measured when they were predicted; 1 = the training data's speed
        self.time_scale = float(cc.get("time_scale", 1.0))
        if not 0.0 < self.time_scale <= 10.0:
            raise ValueError(f"policy.chunk.time_scale {self.time_scale}: must be in (0, 10]")
        self.ticks, self.last_chunk = 0, None
        self.player = ChunkPlayer(cc.get("execute", 5), cc.get("anchor", 5), cc.get("cross", 3))
        self.grasp_player = ChunkPlayer(cc.get("execute", 5), 0, cc.get("cross", 3))   # the grasp flag, same timing
        self.grasp_ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5))
        gp = pc.get("grasp") or {}
        self.g_on, self.g_off = float(gp.get("close_above", 0.6)), float(gp.get("open_below", 0.4))
        self.g_off_conf = self.g_off
        if not 0.0 <= self.g_off <= self.g_on <= 1.0:
            raise ValueError(f"policy.grasp: need 0 <= open_below ({self.g_off}) <= close_above ({self.g_on}) <= 1")
        self.g_close_s, self.g_open_s = float(gp.get("close_s", 1.0)), float(gp.get("open_s", 1.0))
        self.g_lead = int(gp.get("lead_steps", 0))
        self.q_open = _posture(gp.get("open"), hand.NEUTRAL_RAD)
        self.q_closed = _posture(gp.get("closed"), hand.NEUTRAL_RAD)
        self.g_closing, self.grip, self.grasp_p = False, 0.0, 0.0
        po = gp.get("pre_offset") or {}
        self.pre_offset = np.asarray(po.get("offset_m", [0.0, 0.0, 0.0]), dtype=np.float64).reshape(3)
        self.pre_from = float(po.get("from_p", 0.2))
        self.pre_fade_s = float(po.get("fade_s", 0.5))
        if not 0.0 <= self.pre_from < self.g_on:
            raise ValueError(f"policy.grasp.pre_offset.from_p {self.pre_from}: must be in [0, close_above)")
        self.pre_w, self.pre_was_closing = 0.0, False
        self.state_input = gp.get("state_input", "command")
        if self.state_input not in ("command", "unknown"):
            raise ValueError(f"policy.grasp.state_input {self.state_input!r}: command or unknown")
        if getattr(self.core, "grasp_input", False) and not self.grasp:
            raise ValueError("the model takes the grasp state but policy.model.grasp is off")
        dc = pc.get("done") or {}
        self.has_done = bool(getattr(self.core, "has_done", False))
        self.done_enabled = bool(dc.get("enabled", True)) and self.has_done
        self.done_above = float(dc.get("above", 0.8))
        self.done_ticks = int(dc.get("ticks", 5))
        self.done_need_tray = bool(dc.get("need_over_tray", True))
        self.done_need_open = bool(dc.get("need_open", True))
        self.done_then = dc.get("then", "hold")
        if self.done_then not in ("hold", "home"):
            raise ValueError(f"policy.done.then {self.done_then!r}: hold or home")
        self.done_player = ChunkPlayer(cc.get("execute", 5), 0, cc.get("cross", 3))
        self.done_ensembler = TemporalEnsembler(cc.get("window_s", 1.0), cc.get("k", 0.5))
        self.done_p, self.done_count, self.done_plan = 0.0, 0, None
        self.finished, self.finish_reason = False, ""
        gc = pc.get("carry") or {}
        self.carry_trigger = gc.get("trigger", "pregrasp")
        if self.carry_trigger not in ("pregrasp", "grasp"):
            raise ValueError(f"policy.carry.trigger {self.carry_trigger!r}: pregrasp or grasp")
        if self.carry_trigger == "grasp" and not self.grasp:
            raise ValueError("policy.carry.trigger grasp needs a grasp policy (policy.model.grasp: true)")
        self.carry_attach = bool(gc.get("attach", False))
        self.pg_centre = float(gc.get("pregrasp_centre_m", 0.04))
        self.pg_surface = float(gc.get("pregrasp_surface_m", 0.015))
        self.pg_ticks = int(gc.get("pregrasp_ticks", 2))
        self.release_open = float(gc.get("release_open_ratio", 1.3))
        self.cube_id, self.tray_id = int(gc.get("cube_index", 0)), int(gc.get("tray_index", 1))
        self.slots = None
        self.q_cmd = None
        self.note = None          # carry phase, shown by policy_node
        self.debug = {}           # what the last act() computed (policy_node publishes it on POLICY_DEBUG)

    # --- helpers --------------------------------------------------------------------------
    def _keypoints(self, obs):
        pts = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=self.human_scale)[self.idx]
        return transform_points(self.T_model_base, pts)

    def _objects(self, obs):
        xyz = obs.objects.xyz[self.slots]
        ok = np.isfinite(xyz).all(1)
        self.last_obj[ok] = xyz[ok]
        return int(ok.sum())

    def _pick_slots(self, xyz, obj_id, valid):
        if self.object_slots == "ordered":
            if len(xyz) != self.n_obj:
                raise RuntimeError(f"object_slots ordered: the tracker publishes {len(xyz)} points, the model wants "
                                   f"{self.n_obj} (vision.n_points / policy.model.n_obj_points)")
            if self.n_points and sum(self.n_points) == self.n_obj:
                want = np.concatenate([np.full(n, k) for k, n in enumerate(self.n_points)])
                if not np.array_equal(np.asarray(obj_id), want):
                    raise RuntimeError(f"object_slots ordered: the tracker's object ids are not the slot layout "
                                       f"{self.n_points} (is the FoundationPose tracker running?)")
            if not valid.all():
                raise RuntimeError(f"object_slots ordered: {int((~valid).sum())} of {len(xyz)} object points missing "
                                   "at Start (an object not registered? send Track objects again)")
            return np.arange(self.n_obj)
        good = np.nonzero(valid)[0]
        rng = np.random.default_rng(self.seed)
        return rng.choice(good, self.n_obj, replace=len(good) < self.n_obj)

    def _floor(self, target):
        if self.tip_floor_z is not None and target is not None:
            target = np.array(target, dtype=np.float64)
            n = min(5, len(target)) if not self.palm_only else len(target)   # fingertips, or the palm points
            target[:n, 2] = np.maximum(target[:n, 2], self.tip_floor_z)
        return target

    def _over_tray(self, centre):
        """centre (3,) inside the tray points' xy bounding box."""
        tray = self.obj_id_slots == self.tray_id
        if not tray.any():
            return False
        lo, hi = self.last_obj[tray, :2].min(0), self.last_obj[tray, :2].max(0)
        return bool(np.all(centre[:2] > lo) and np.all(centre[:2] < hi))

    def _cube_over_tray(self):
        cube = self.obj_id_slots == self.cube_id
        return bool(cube.any()) and self._over_tray(self.last_obj[cube].mean(0))

    def _carry(self, obs, tips_now, T_palm):
        """Pre-grasp detection, and (carry.attach) the cube points held rigidly in the palm while carried.
        -> pregrasp flag, carry phase."""
        cube = self.obj_id_slots == self.cube_id
        if not cube.any():
            return False, "none"
        if self.attached is not None:
            T_palm_cube, open0 = self.attached
            self.last_obj[cube] = transform_points(T_palm @ T_palm_cube, self.cube_in_palm)
            centre = self.last_obj[cube].mean(0)
            spread = float(np.linalg.norm(tips_now - tips_now.mean(0), axis=1).mean())
            over_tray = self._over_tray(centre)
            if over_tray and spread > self.release_open * open0:
                self.attached = None
                return False, "released"
            return False, "carry"
        pts = self.last_obj[cube]
        centre = pts.mean(0)
        d_surf = np.min(np.linalg.norm(tips_now[:, None] - pts[None], axis=-1), axis=1)
        pre = np.linalg.norm(tips_now.mean(0) - centre) <= self.pg_centre and int((d_surf <= self.pg_surface).sum()) >= 3
        if self.carry_trigger == "grasp":            # the policy's own grasp: the hand fully closed
            pre = self.g_closing and self.grip >= 1.0
        self.pg_count = self.pg_count + 1 if pre else 0
        if self.pg_count >= self.pg_ticks:
            if self.carry_attach:
                self.cube_in_palm = transform_points(np.linalg.inv(T_palm), pts)
                spread = float(np.linalg.norm(tips_now - tips_now.mean(0), axis=1).mean())
                self.attached = (np.eye(4), spread)
                return True, "attach"
            return True, "pregrasp"
        return False, "approach"

    # --- Policy interface -----------------------------------------------------------------
    def reset(self, obs):
        if obs.objects is None:
            raise RuntimeError("no object points: start tracking first (Track objects on the dashboard)")
        xyz, obj_id = obs.objects.xyz, obs.objects.obj_id
        valid = np.isfinite(xyz).all(1)
        for k, need in enumerate(self.min_valid):
            have = int(valid[obj_id == k].sum())
            if have < need:
                raise RuntimeError(f"object {k}: {have} tracked points, policy.min_valid needs {need}")
        self.slots = self._pick_slots(xyz, obj_id, valid)
        self.obj_id_slots = np.asarray(obj_id)[self.slots]
        self.last_obj = xyz[self.slots].copy()
        self._objects(obs)
        kp = self._keypoints(obs)
        obj = transform_points(self.T_model_base, self.last_obj)
        # training clamps the window to frame 0 at an episode's start: the first frame, repeated
        self.hand_hist = deque([kp] * self.t_in, maxlen=self.t_in)
        self.obj_hist = deque([obj] * self.t_in, maxlen=self.t_in)
        self.ensembler.reset()
        self.player.reset()
        self.grasp_player.reset()
        self.grasp_ensembler.reset()
        self.g_closing, self.grip, self.grasp_p = False, 0.0, 0.0
        self.pre_w, self.pre_was_closing = 0.0, False
        self.done_player.reset()
        self.done_ensembler.reset()
        self.done_p, self.done_count, self.done_plan = 0.0, 0, None
        self.finished, self.finish_reason = False, ""
        self.grasp_plan = None          # the newest plan's raw grasp probabilities (debug), before lead_steps
        self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()
        self.attached, self.pg_count, self.cube_in_palm = None, 0, None
        if self.h2o is not None:          # smoothness starts from the measured fingers, not the last run
            self.h2o.q_prev = np.clip(self.q_cmd, self.h2o.ik.lower, self.h2o.ik.upper)
        self.note = None
        self.ticks, self.last_chunk = 0, None

    # --- live tuning (policy_node "set {json}", the GUI's Policy card) ---
    # + the VLM coach's skill edits (deploy/coach): the grasp threshold and the pre-grasp palm offset's y / z (m)
    TUNABLE = ("window_s", "k", "lookahead_s", "replan_every", "time_scale", "close_above", "pre_offset_y",
               "pre_offset_z")

    def replan_ticks(self):
        """replan_every counts plan steps: that many training-data steps played, i.e. replan_every * time_scale ticks."""
        return max(1, int(round(self.replan_every * self.time_scale)))

    def params(self):
        """The ensemble settings in use (policy_node reports them in /policy/state)."""
        return {"window_s": self.ensembler.window_s, "k": self.ensembler.k, "lookahead_s": self.lookahead,
                "replan_every": self.replan_every, "time_scale": self.time_scale,
                "close_above": self.g_on, "pre_offset_y": float(self.pre_offset[1]),
                "pre_offset_z": float(self.pre_offset[2])}

    def set_params(self, d):
        """Change ensemble settings while running; checks every value before applying any. -> params()."""
        unknown = set(d) - set(self.TUNABLE)
        if unknown:
            raise ValueError(f"unknown parameter(s) {sorted(unknown)}: {', '.join(self.TUNABLE)}")
        new = {**self.params(), **{k: float(v) for k, v in d.items()}}
        if not 0.0 < new["time_scale"] <= 10.0:
            raise ValueError("time_scale must be in (0, 10]")
        horizon = self.t_out * self.dt * new["time_scale"]
        if not 0.0 < new["window_s"] <= 10.0:
            raise ValueError("window_s must be in (0, 10] s (plan time)")
        if not -5.0 <= new["k"] <= 5.0:
            raise ValueError("k must be in [-5, 5]")
        if not 0.0 <= new["lookahead_s"] <= horizon:
            raise ValueError(f"lookahead_s must be in [0, {horizon:g}] s (the chunk's length)")
        if new["replan_every"] != int(new["replan_every"]) or not 1 <= new["replan_every"] <= self.t_out:
            raise ValueError(f"replan_every must be a whole number of plan steps in [1, {self.t_out}]")
        if not self.pre_from < new["close_above"] <= 1.0:
            raise ValueError(f"close_above must be in (pre_offset.from_p = {self.pre_from}, 1]")
        for key in ("pre_offset_y", "pre_offset_z"):
            if not -0.05 <= new[key] <= 0.05:
                raise ValueError(f"{key} must be in [-0.05, 0.05] m")
        for e in (self.ensembler, self.grasp_ensembler, self.done_ensembler):
            e.window_s, e.k = new["window_s"], new["k"]
        self.lookahead, self.replan_every = new["lookahead_s"], int(new["replan_every"])
        self.time_scale = new["time_scale"]
        # hysteresis kept valid: open_below = the configured one, at most close_above - 0.1
        self.g_on = new["close_above"]
        self.g_off = max(0.0, min(self.g_off_conf, self.g_on - 0.1))
        self.pre_offset[1], self.pre_offset[2] = new["pre_offset_y"], new["pre_offset_z"]
        return self.params()

    def act(self, obs):
        if obs.objects is None:
            raise RuntimeError("object points missing")
        T_palm = self.robot.palm_pose(obs.arm_pos, obs.arm_quat, obs.hand_q)
        kp_base = self.robot.keypoints(obs.arm_pos, obs.arm_quat, obs.hand_q, human=self.human_scale)
        n_valid = self._objects(obs)
        pregrasp, phase = self._carry(obs, kp_base[:5], T_palm)
        kp = transform_points(self.T_model_base, kp_base[self.idx])
        self.hand_hist.append(kp)
        self.obj_hist.append(transform_points(self.T_model_base, self.last_obj))
        infer_ms, chunk, g_chunk, d_chunk = 0.0, None, None, None
        if self.mode == "ensemble":
            need = self.last_chunk is None or self.ticks % self.replan_ticks() == 0
            self.ticks += 1
        else:
            need = self.player.need_plan()
        if need:
            t_pred = time.perf_counter()
            if self.grasp:
                chunk, g_chunk, d_chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist),
                                                            with_grasp=True, grasp_state=self.grasp_state_in())
            else:
                chunk = self.core.predict(np.stack(self.hand_hist), np.stack(self.obj_hist))
            infer_ms = 1e3 * (time.perf_counter() - t_pred)
            chunk = transform_points(self.T_base_model, chunk.reshape(-1, 3)).reshape(chunk.shape)
            if g_chunk is not None:       # read lead_steps ahead: shift the flag plan, last value held
                self.grasp_plan = np.asarray(g_chunk, dtype=np.float64).reshape(-1).copy()
                g_chunk = np.concatenate([g_chunk[self.g_lead:], np.repeat(g_chunk[-1:], min(self.g_lead, len(g_chunk)))])
                g_chunk = g_chunk[:, None, None]                          # (T, 1, 1): the executors' layout
            if d_chunk is not None:
                self.done_plan = np.asarray(d_chunk, dtype=np.float64).reshape(-1).copy()
                d_chunk = self.done_plan[:, None, None]
        if self.mode == "ensemble":
            if chunk is not None:
                self.ensembler.add(obs.t, chunk, self.dt, start=kp_base[self.idx],
                                   scale=self.time_scale)
                self.last_chunk = chunk
            tau = obs.t
            #tau = obs.t + self.lookahead
            target = self.ensembler.query(tau, now=obs.t)
            if target is None:                  # past the end of every chunk (replan_every too long): hold its end
                target = self.last_chunk[-1]
            spread = self.ensembler.spread(tau)
            plan = self.last_chunk
            if g_chunk is not None:
                self.grasp_ensembler.add(obs.t, g_chunk, self.dt, scale=self.time_scale)
            g_now = self.grasp_ensembler.query(tau) if self.grasp else None
            if d_chunk is not None:
                self.done_ensembler.add(obs.t, d_chunk, self.dt, scale=self.time_scale)
            d_now = self.done_ensembler.query(tau) if self.has_done else None
        else:
            if chunk is not None:
                self.player.add(chunk, kp_base[self.idx])
                if g_chunk is not None:
                    self.grasp_player.add(g_chunk)
                if d_chunk is not None:
                    self.done_player.add(d_chunk)
            plan = self.player.remaining()
            target = self.player.step()
            g_now = self.grasp_player.step() if self.grasp else None
            d_now = self.done_player.step() if self.has_done else None
            spread = 0.0
        if g_now is not None:
            self._grasp_update(float(np.asarray(g_now).reshape(-1)[0]))
            self._pre_offset_update()
            if self.pre_w > 0.0:
                target = np.asarray(target, dtype=np.float64) + self.pre_w * self.pre_offset
        if d_now is not None:
            self._done_update(float(np.asarray(d_now).reshape(-1)[0]))
        target = self._floor(target)
        wrist_meas = obs.hand_q[self.robot.wrist_index]
        rot_deg = 0.0
        if self.palm_only:
            q_hand = (1.0 - self.grip) * self.q_open + self.grip * self.q_closed
            pos, quat, q, _ = self.robot.solve_palm(target, q_hand, wrist_meas=wrist_meas, human=self.human_scale)
            tip_err = np.zeros(5)
        elif self.k >= 8:
            pos, quat, q, tip_err = self.robot.solve(target, self.q_cmd, wrist_meas=wrist_meas)
        else:
            pos, quat, q, tip_err, _, rot = self.robot.solve_tips(target, self.q_cmd, T_palm, wrist_meas=wrist_meas,
                                                                  iters=self.tips_iters, max_rot_rad=self.tips_max_rot,
                                                                  retarget=self.h2o)
            rot_deg = float(np.degrees(rot))
        self.q_cmd = q
        self.debug = {"keypoints_now": kp_base[self.idx], "chunk": plan, "target": target,
                      "arm_pos": pos, "arm_quat": quat, "wrist_deg": float(np.degrees(q[self.robot.wrist_index])),
                      "tip_err_mm": 1e3 * tip_err, "infer_ms": infer_ms, "n_obj_valid": n_valid,
                      "pregrasp": float(pregrasp), "attached": float(self.attached is not None),
                      # grasp timing analysis (tools/grasp_timing.py): measured palm centroid (wrist + knuckles),
                      # this tick's target centroid (= the target palm for palm policies), object centroids by id
                      "palm_now": kp_base[5:8].mean(0), "target_center": np.asarray(target).mean(0),
                      "obj_centers": np.stack([self.last_obj[self.obj_id_slots == k].mean(0)
                                               for k in np.unique(self.obj_id_slots)])}
        self.note = phase
        if self.grasp:
            self.debug.update(grasp_p=self.grasp_p, grasp_on=float(self.g_closing), grip=self.grip,
                              pre_offset_w=self.pre_w)
            if self.grasp_plan is not None:
                self.debug["grasp_plan"] = self.grasp_plan
            self.note = f"{phase}, hand {self._grasp_state()}"
        if self.has_done:
            self.debug.update(done_p=self.done_p, done_count=float(self.done_count))
            if self.done_plan is not None:
                self.debug["done_plan"] = self.done_plan
            if self.finished:
                self.note = f"done ({self.finish_reason})"
        info = {"ik_err_mm": float(np.nanmax(tip_err) * 1e3), "obj_tracked": n_valid, "infer_ms": infer_ms,
                "chunk_spread_mm": spread * 1e3, "replanned": float(chunk is not None), "palm_rot_deg": rot_deg, "pregrasp": float(pregrasp),
                "attached": float(self.attached is not None),
                "target_move_mm": float(np.linalg.norm(target[:5] - kp_base[self.idx][:5], axis=1).max() * 1e3)}
        if self.grasp:
            info.update({"grasp_p": self.grasp_p, "grasp_on": float(self.g_closing), "grip": self.grip,
                         "pre_offset_mm": float(1e3 * self.pre_w * np.linalg.norm(self.pre_offset))})
            if getattr(self.core, "grasp_input", False):
                info["grasp_state_in"] = float(self.grasp_state_in())
        if self.has_done:
            info.update({"done_p": self.done_p, "done_count": float(self.done_count)})
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info=info)

    def _grasp_update(self, p):
        """The grasp flag's probability at this tick -> hysteresis (close_above / open_below) -> grip ramp (0 open .. 1 closed)."""
        self.grasp_p = p
        if p >= self.g_on:
            self.g_closing = True
        elif p <= self.g_off:
            self.g_closing = False
        rate = self.dt / self.g_close_s if self.g_closing else -self.dt / self.g_open_s
        g = self.grip + rate
        self.grip = 1.0 if g > 1.0 - 1e-9 else 0.0 if g < 1e-9 else float(g)   # exact ends (0.1 * 10 != 1.0)

    def _pre_offset_update(self):
        """Weight 0..1 of policy.grasp.pre_offset: hand fully open -> follows the flag's probability from from_p
        (0) to close_above (1); closing (and the onset tick) -> 1; then closed -> fades out over fade_s; opening -> 0."""
        if not self.g_closing:
            if self.grip <= 0.0:
                self.pre_w = float(np.clip((self.grasp_p - self.pre_from) / (self.g_on - self.pre_from), 0.0, 1.0))
            else:
                self.pre_w = 0.0
        elif self.grip < 1.0 or not self.pre_was_closing:
            self.pre_w = 1.0
        else:
            self.pre_w = max(0.0, self.pre_w - self.dt / self.pre_fade_s) if self.pre_fade_s > 0 else 0.0
        self.pre_was_closing = self.g_closing

    def grasp_state_in(self):
        """The grasp state fed to grasp_input models: 1 closing/closed, 0 open/opening (the training label: 1 from
        the closing onset to the frame before the opening starts); 2 = unknown (policy.grasp.state_input)."""
        if self.state_input == "unknown":
            return 2
        return 1 if self.g_closing else 0

    def _done_update(self, p):
        """The done probability at this tick -> count of consecutive ticks >= done.above with the cube over the tray
        and the hand open -> finished after done.ticks."""
        self.done_p = p
        ok = p >= self.done_above
        if ok and self.done_need_tray:
            ok = self._cube_over_tray()
        if ok and self.done_need_open:
            ok = (not self.g_closing) and self.grip <= 0.0
        self.done_count = self.done_count + 1 if ok else 0
        if self.done_enabled and not self.finished and self.done_count >= self.done_ticks:
            self.finished = True
            self.finish_reason = f"p_done {p:.2f} for {self.done_count} ticks"

    def _grasp_state(self):
        if self.g_closing:
            return "closed" if self.grip >= 1.0 else "closing"
        return "open" if self.grip <= 0.0 else "opening"

    def home_action(self, obs, home_pos, home_quat, hand_q):
        """policy_node's `home`. 8 keypoints: through the same path as act() (a chunk of t_out identical home
        keypoints into the ensembler, so a policy run's chunks blend out). 5 fingertips: the home flange pose and
        hand_q directly (a fingertip-only fit can't reproduce a palm pose exactly)."""
        if self.q_cmd is None:
            self.q_cmd = np.asarray(obs.hand_q, dtype=np.float64).copy()
        if self.k < 8 or self.mode == "player":
            self.q_cmd = np.asarray(hand_q, dtype=np.float64).copy()
            return Action(hand_q=self.q_cmd, arm_pos=np.asarray(home_pos, np.float64),
                          arm_quat=np.asarray(home_quat, np.float64), info={"ik_err_mm": 0.0})
        kp_home = self.robot.keypoints(home_pos, home_quat, hand_q, human=self.human_scale)[self.idx]   # base frame
        chunk = np.repeat(kp_home[None], self.t_out, axis=0)
        self.ensembler.add(obs.t, chunk, self.dt)
        target = self.ensembler.query(obs.t + self.lookahead)
        pos, quat, q, tip_err = self.robot.solve(target, self.q_cmd, wrist_meas=obs.hand_q[self.robot.wrist_index])
        self.q_cmd = q
        return Action(hand_q=q, arm_pos=pos, arm_quat=quat, info={"ik_err_mm": float(np.nanmax(tip_err) * 1e3)})
