"""VLM coach card: runs the optional AI recovery experiment (Task X brief, slides 8-9) from the station GUI.

Flow per case: New case (method vlm | fixed, start settings sent to the policy) -> Home, Start as usual -> frames are
captured automatically while Running (every capture.auto_s, capture.grasp_delay_s after the grasp onset, 2 s after the run ends; Capture frame
adds one by hand) -> mark the outcome -> failed: Propose correction (vlm: the frames go to the model; fixed: the next
edit of baseline_order) -> the validated edit is sent to policy_node ("set {json}") -> reset the scene to the same
layout, Home, Start -> ... Logs: runs/vlm/<case>/<method>/ (deploy/coach/session.py). Config: config/vlm_coach.yaml
($IMITATE_VLM_COACH overrides).
"""
import json
import os
import shutil
import threading
import traceback
from pathlib import Path

import yaml
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QGridLayout, QLabel, QLineEdit, QPlainTextEdit,
                               QVBoxLayout, QWidget)

from deploy import config as cfg
from deploy.coach.annotate import annotate
from deploy.coach.session import CoachSession
from deploy.ros_util import image_to_numpy
from deploy.station import theme
from deploy.station.views.base import StationCard
from deploy.station.views.controls import flow, muted

STALE_S = 1.0
END_DELAY_S = 2.0      # the "end" frame: this long after the run stops (did the cube stay in the tray?)


def load_coach_conf():
    path = cfg.resolve(os.environ.get("IMITATE_VLM_COACH", "config/vlm_coach.yaml"))
    conf = yaml.safe_load(Path(path).read_text())
    conf["runs_dir"] = str(cfg.resolve(conf.get("runs_dir", "runs/vlm")))
    if conf.get("reference_dir"):
        conf["reference_dir"] = str(cfg.resolve(conf["reference_dir"]))
    return conf, path


class CoachDock(StationCard):
    TITLE = "VLM coach"
    MIN_PERIOD_S = 0.1

    def __init__(self, ctx):
        super().__init__(ctx)
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self.session, self.worker, self.worker_out = None, None, None
        self.prev_status, self.run_t0, self.run_s, self.last_auto, self.prev_grasp_on = None, None, None, 0.0, False
        self.end_due = None
        try:
            self.conf, self.conf_path = load_coach_conf()
            self.session = CoachSession(self.conf, self.conf["runs_dir"])
        except Exception as e:  # noqa: BLE001
            lay.addWidget(QLabel(f"VLM coach not available: {e}"))
            self.setWidget(w)
            return
        cams = ctx.cameras
        self.cam = (self.conf.get("capture") or {}).get("camera") or (cams[0] if cams else None)
        self.auto_s = float((self.conf.get("capture") or {}).get("auto_s", 1.0))
        # the grasp frame: this long after the hand starts closing (0 = at the onset itself, hand still open)
        self.grasp_delay_s = float((self.conf.get("capture") or {}).get("grasp_delay_s", 1.0))
        self.grasp_due = None

        g = QGridLayout()
        g.setHorizontalSpacing(12)
        g.setVerticalSpacing(4)
        self.case_name = QLineEdit("case1")
        self.method = QComboBox()
        self.method.addItems(["vlm", "fixed"])
        g.addWidget(muted("Case"), 0, 0)
        g.addWidget(self.case_name, 0, 1)
        g.addWidget(muted("Method"), 1, 0)
        g.addWidget(self.method, 1, 1)
        self.start_sb = {}
        nominal = self._nominal()
        for r, name in enumerate(self.session.space.enabled, start=2):
            s = self.session.space.specs[name]
            sb = QDoubleSpinBox()
            sb.setDecimals(3)
            sb.setRange(s.lo * s.scale, s.hi * s.scale)
            sb.setSingleStep(s.step * s.scale)
            sb.setValue(nominal[name] * s.scale)
            sb.setToolTip("start value of this case (a perturbation = a value away from the nominal one)")
            g.addWidget(muted(f"Start {name}{s.unit}"), r, 0)
            g.addWidget(sb, r, 1)
            self.start_sb[name] = sb
        g.setColumnStretch(1, 1)
        lay.addLayout(g)

        self.b_new = theme.button("New case")
        self.b_new.clicked.connect(self.new_case)
        self.b_cap = theme.button("Capture frame")
        self.b_cap.clicked.connect(lambda: self.capture("manual"))
        self.auto = QCheckBox("Auto-capture while Running")
        self.auto.setChecked(True)
        lay.addWidget(flow([self.b_new, self.b_cap, self.auto]))
        self.b_ok, self.b_fail = theme.button("Outcome: success"), theme.button("Outcome: fail", kind="danger")
        self.b_ok.clicked.connect(lambda: self.outcome("success"))
        self.b_fail.clicked.connect(lambda: self.outcome("fail"))
        self.b_prop = theme.button("Propose correction")
        self.b_prop.clicked.connect(self.propose)
        self.b_ref = theme.button("Save as reference")
        self.b_ref.setToolTip("copy this attempt's selected frames to <runs_dir>/reference (a successful nominal run); "
                              "then set reference_dir in vlm_coach.yaml and freeze it")
        self.b_ref.clicked.connect(self.save_reference)
        lay.addWidget(flow([self.b_ok, self.b_fail, self.b_prop, self.b_ref]))
        self.state = QLabel()
        self.state.setWordWrap(True)
        lay.addWidget(self.state)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setFont(theme.mono_font(11))
        self.log.setMinimumHeight(160)
        lay.addWidget(self.log)
        lay.addWidget(theme.hint(f"Config {self.conf_path}; enabled edits {self.session.space.enabled}; "
                                 f"camera {self.cam}; provider {self.conf.get('vlm', {}).get('provider')}."))
        self.setWidget(w)
        self._buttons()

    # --- helpers -----------------------------------------------------------------------------------
    def maybe_refresh(self, now):          # also when scrolled out of view: auto-capture must not stop
        if now - self._last_refresh >= self.MIN_PERIOD_S:
            self._last_refresh = now
            self.refresh(now)

    def _say(self, text):
        self.log.appendPlainText(text)
        self.ctx.events.add("info", "coach", text.splitlines()[0])

    def _nominal(self):
        live = (self.ctx.bridge.policy_state or {}).get("params") or {}
        gp = self.ctx.conf["policy"].get("grasp") or {}
        off = ((gp.get("pre_offset") or {}).get("offset_m") or [0.0, 0.0, 0.0])
        conf = {"close_above": float(gp.get("close_above", 0.6)), "pre_offset_y": float(off[1]),
                "pre_offset_z": float(off[2])}
        return {n: float(live.get(n, conf.get(n, 0.0))) for n in self.session.space.specs}

    def _send(self, params):
        sub = {n: params[n] for n in self.session.space.enabled}
        self.ctx.run_command("policy", "set " + json.dumps(sub))

    def _hand_state(self):
        d = self.ctx.bridge.latest_policy_debug()
        if d is None or self.ctx.now() - d[0] > STALE_S:
            return "", False
        on, grip = bool(d[1].get("grasp_on", 0.0)), float(d[1].get("grip", 0.0))
        state = ("closed" if grip >= 1.0 else "closing") if on else ("open" if grip <= 0.0 else "opening")
        return state, on

    def _overlay_data(self, now):
        st = self.ctx.store

        def fresh(key):
            t, v = st.last(key)
            return v if t is not None and now - t <= STALE_S else None
        return {"objects": self.ctx.bridge.latest_objects(), "arm_pos": fresh("arm.pos"), "arm_quat": fresh("arm.quat"),
                "hand_q": fresh("hand.q"), "robot_hand": self.ctx.robot_hand}

    # --- actions -------------------------------------------------------------------------------------
    def new_case(self):
        if self.ctx.policy_status() not in ("idle", "fault", None):
            return self._say("New case: stop the policy first.")
        start = self._nominal()
        for n, sb in self.start_sb.items():
            start[n] = round(sb.value() / self.session.space.specs[n].scale, 9)
        try:
            c = self.session.new_case(self.case_name.text().strip() or "case", self.method.currentText(), start)
        except Exception as e:  # noqa: BLE001
            return self._say(f"New case failed: {e}")
        self._send(c["params"])
        self.log.clear()
        self._say(f"Case {c['case']} / {c['method']} -> {c['dir']}\nStart settings {self.session._fmt(c['params'])} "
                  "sent to the policy. Reset the scene, Home, Start.")

    def capture(self, why):
        s = self.session
        if s is None or s.case is None or s.case["done"]:
            return
        if self.cam is None or self.cam not in self.ctx.cams:
            return self._say(f"capture: no calibrated colour camera ({self.cam})")
        latest = self.ctx.bridge.latest_image(f"{self.cam}.color")
        if latest is None:
            return self._say("capture: no frames")
        now = self.ctx.now()
        t = 0.0 if self.run_t0 is None else now - self.run_t0
        hand_state, _ = self._hand_state()
        c = s.case
        header = f"{c['case']} {c['method']} attempt {c['attempt']}  t={t:.1f}s  hand {hand_state or '?'}"
        try:
            img, crop, _ = annotate(image_to_numpy(latest[0]), self.ctx.cams[self.cam], self._overlay_data(now), header)
            p = s.add_frame(img, crop, t, why, hand_state)
        except Exception as e:  # noqa: BLE001
            return self._say(f"capture failed: {e}")
        if why != "auto":
            self._say(f"frame {Path(p).name}")

    def outcome(self, what):
        s = self.session
        if s.case is None or s.case["done"] or len(s.case["attempts"]) == s.case["attempt"]:
            return
        if not s.frames:
            return self._say("No frames for this attempt: run it first (or Capture frame).")
        s.end_attempt(what, run_s=self.run_s)
        self._say(f"Attempt {s.case['attempt']}: {what}" + (f" ({self.run_s:.1f} s)" if self.run_s else "")
                  + (f"\nCase over: {s.case['result']}" if s.case["done"] else ""))

    def propose(self):
        if self.worker is not None or not self.session.can_propose():
            return
        self._say(f"Asking for a correction ({self.session.case['method']}) ...")

        def job():
            try:
                self.worker_out = ("ok", self.session.decide())
            except Exception as e:  # noqa: BLE001
                self.worker_out = ("error", f"{e}\n{traceback.format_exc(limit=2)}")
        self.worker_out = None
        self.worker = threading.Thread(target=job, daemon=True)
        self.worker.start()

    def _decided(self):
        kind, rec = self.worker_out
        self.worker, self.worker_out = None, None
        if kind == "error":
            return self._say(f"decision failed: {rec}")
        p = rec.get("proposal") or {}
        v = rec["verdict"]
        lines = [f"Decision {rec['decision']} ({rec['latency_s']} s): "
                 f"{'VALID' if v['ok'] else 'INVALID'}{' (abstain)' if v['abstain'] else ''}: {v['reason']}"]
        if isinstance(p, dict) and p.get("failure"):
            lines.append(f"  diagnosis {p.get('failure')} (frames {p.get('evidence_frames')}): {p.get('reason', '')}")
        c = self.session.case
        if v["ok"] and not v["abstain"]:
            self._send(c["params"])
            lines.append(f"  applied -> {self.session._fmt(c['params'])}. Reset the scene (same layout), Home, Start.")
        elif c["done"]:
            lines.append(f"  case over: {c['result']}")
        else:
            lines.append("  slot used, settings unchanged: Propose correction again for the same attempt.")
        self._say("\n".join(lines))

    def save_reference(self):
        s = self.session
        if s.case is None or not s.case["attempts"] or s.case["attempts"][-1]["outcome"] != "success":
            return self._say("Save as reference: needs an attempt marked success.")
        frames = s.case["attempts"][-1]["frames"]
        s.frames = frames
        dst = Path(self.conf["runs_dir"]) / "reference"
        dst.mkdir(parents=True, exist_ok=True)
        for f in s.select_frames(max_crops=0):
            shutil.copy(f["path"], dst / Path(f["path"]).name)
        s.frames = []
        self._say(f"Reference frames in {dst}: set reference_dir: {dst} in vlm_coach.yaml (then freeze it).")

    # --- refresh -------------------------------------------------------------------------------------
    def _buttons(self):
        s = self.session
        c = s.case if s else None
        open_case = c is not None and not c["done"]
        idle = self.ctx.policy_status() in ("idle", "fault", None)
        busy = self.worker is not None
        need_outcome = open_case and len(c["attempts"]) < c["attempt"]
        self.b_new.setEnabled(idle and not busy)
        self.b_cap.setEnabled(open_case)
        self.b_ok.setEnabled(need_outcome and idle and not busy)
        self.b_fail.setEnabled(need_outcome and idle and not busy)
        self.b_prop.setEnabled(idle and not busy and s.can_propose())
        if c is None:
            self.state.setText("No case. Set the start values, then New case.")
        else:
            live = (self.ctx.bridge.policy_state or {}).get("params") or {}
            in_use = ", ".join(f"{n}={live[n]:.4g}" for n in s.space.enabled if n in live) or "?"
            self.state.setText(f"<b>{c['case']} / {c['method']}</b> attempt {c['attempt']}, corrections used "
                               f"{c['slots_used']}/{s.budget}, frames {len(s.frames)}"
                               f"{' · ASKING THE MODEL' if busy else ''}<br>case settings {s._fmt(c['params'])} · "
                               f"policy reports {in_use}" + (f"<br><b>{c['result']}</b>" if c["done"] else ""))

    def refresh(self, now):
        if self.session is None:
            return
        status = self.ctx.policy_status()
        c = self.session.case
        armed = c is not None and not c["done"] and len(c["attempts"]) < c["attempt"]
        if status == "running" and self.prev_status != "running":
            self.run_t0, self.run_s, self.end_due, self.prev_grasp_on = now, None, None, False
            self.grasp_due = None
            if armed and self.auto.isChecked():
                self.capture("start")
                self.last_auto = now
        elif status != "running" and self.prev_status == "running" and self.run_t0 is not None:
            self.run_s = now - self.run_t0
            self.end_due = now + END_DELAY_S if armed else None
        if status == "running" and armed and self.auto.isChecked():
            _, on = self._hand_state()
            if on and not self.prev_grasp_on and self.grasp_due is None:
                self.grasp_due = now + self.grasp_delay_s
            self.prev_grasp_on = on
            if now - self.last_auto >= self.auto_s:
                self.last_auto = now
                self.capture("auto")
        if self.grasp_due is not None and now >= self.grasp_due:     # also if the run ended in between
            self.grasp_due = None
            if armed:
                self.capture("grasp" if self.grasp_delay_s > 0 else "onset")
        if self.end_due is not None and now >= self.end_due:
            self.end_due = None
            if armed:
                self.capture("end")
        self.prev_status = status
        if self.worker is not None and self.worker_out is not None:
            self._decided()
        self._buttons()
