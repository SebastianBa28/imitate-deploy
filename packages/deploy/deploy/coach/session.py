"""One recovery case of the VLM coach experiment (Task X brief, slide 9), method "vlm" or "fixed", with its log on disk.
No ROS, no Qt: the GUI card (deploy/station/views/coach.py) and tools/vlm_offline.py drive it.

    runs/vlm/<case>/<method>/session.json             settings, attempts, decisions (rewritten after every change)
    runs/vlm/<case>/<method>/attempt_<k>/NN_<why>.jpg  annotated frames (+ NN_<why>_crop.jpg)
    runs/vlm/<case>/<method>/decision_<k>/             prompt.txt, prompt images, answer.txt, verdict.json

A case: attempt 1 with the start settings -> outcome -> (failed, slots left) a proposal -> validated -> applied ->
the next attempt, ... at most 1 + budget attempts. Every proposal uses a slot: valid, invalid, abstain or timeout.
"""
import datetime as dt
import json
import time
from pathlib import Path

import cv2
import numpy as np

from deploy.coach import vlm
from deploy.coach.annotate import downscale
from deploy.coach.edits import EditSpace, fixed_order_proposal, validate

KEY_WHY = ("start", "onset", "grasp", "manual", "end")   # grasp = capture.grasp_delay_s after the onset


def _now():
    return dt.datetime.now().isoformat(timespec="seconds")


class CoachSession:
    def __init__(self, conf, root):
        """conf: the parsed config/vlm_coach.yaml; root: the runs directory."""
        self.conf, self.root = conf, Path(root)
        self.space = EditSpace(conf)
        self.budget = int(conf.get("budget", 2))
        self.case = None

    # --- case -------------------------------------------------------------------------------------
    def new_case(self, name, method, start_params):
        if method not in ("vlm", "fixed"):
            raise ValueError("method: vlm or fixed")
        missing = [n for n in self.space.enabled if n not in start_params]
        if missing:
            raise ValueError(f"start settings miss {missing}")
        d = self.root / name / method
        if (d / "session.json").exists():
            d = self.root / name / f"{method}_{dt.datetime.now():%H%M%S}"     # never overwrite a logged case
        d.mkdir(parents=True)
        self.dir = d
        self.case = {"case": name, "method": method, "started": _now(), "dir": str(d),
                     "start_params": dict(start_params), "params": dict(start_params), "tried": [dict(start_params)],
                     "attempt": 1, "slots_used": 0, "done": False, "result": None, "attempts": [], "decisions": [],
                     "frozen": {"enabled": self.space.enabled, "budget": self.budget,
                                "edits": {n: vars(self.space.specs[n]) for n in self.space.enabled},
                                "vlm": {k: v for k, v in (self.conf.get("vlm") or {}).items() if k != "fake_answer"},
                                "baseline_order": self.conf.get("baseline_order")}}
        self.frames = []
        self._save()
        return self.case

    def _save(self):
        (self.dir / "session.json").write_text(json.dumps(self.case, indent=2, default=float))

    @property
    def attempt_dir(self):
        d = self.dir / f"attempt_{self.case['attempt']}"
        d.mkdir(exist_ok=True)
        return d

    # --- frames ---------------------------------------------------------------------------------------
    def add_frame(self, img, crop, t, why, hand_state=""):
        """An annotated frame of the running attempt (BGR), t = seconds since its Start."""
        if self.case is None or self.case["done"]:
            raise RuntimeError("no open case")
        n = len(self.frames) + 1
        p = self.attempt_dir / f"{n:02d}_{why}.jpg"
        cv2.imwrite(str(p), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
        cp = None
        if crop is not None:
            cp = p.with_name(p.stem + "_crop.jpg")
            cv2.imwrite(str(cp), crop, [cv2.IMWRITE_JPEG_QUALITY, 92])
        self.frames.append({"path": str(p), "crop": None if cp is None else str(cp), "t": float(t), "why": why,
                            "hand": hand_state})
        return p

    def select_frames(self, max_frames=None, max_crops=None):
        """The frames sent to the model, in time order: start, end, grasp onset and manual ones first, then evenly
        spaced automatic ones up to max_frames. Crops on the last max_crops frames up to the grasp onset (the hand
        over the cube), or on the manual ones without an onset."""
        mf = int(max_frames or self.conf.get("max_frames", 6))
        mc = int(self.conf.get("max_crops", 3) if max_crops is None else max_crops)
        fr = sorted(self.frames, key=lambda f: f["t"])
        if len(fr) <= mf:
            pick = fr
        else:
            keys = [f for f in fr if f["why"] in KEY_WHY]
            if len(keys) > mf:
                idx = np.linspace(0, len(keys) - 1, mf).round().astype(int)
                keys = [keys[i] for i in sorted(set(idx))]
            rest = [f for f in fr if f not in keys]
            n = mf - len(keys)
            if n > 0 and rest:
                idx = np.linspace(0, len(rest) - 1, min(n, len(rest))).round().astype(int)
                keys += [rest[i] for i in sorted(set(idx))]
            pick = sorted(keys, key=lambda f: f["t"])
        onset = next((f["t"] for f in pick if f["why"] in ("onset", "grasp")), None)
        cand = [f for f in pick if f["crop"] and (f["t"] <= onset if onset is not None else f["why"] == "manual")]
        crops = {f["path"] for f in cand[-mc:]} if mc > 0 else set()
        return [{**f, "use_crop": f["path"] in crops} for f in pick]

    # --- outcome ------------------------------------------------------------------------------------
    def end_attempt(self, outcome, run_s=None, note=""):
        """outcome: success | fail (judged by the brief's criteria: in the tray, still there 3 s later, < 90 s)."""
        if outcome not in ("success", "fail"):
            raise ValueError("outcome: success or fail")
        c = self.case
        c["attempts"].append({"attempt": c["attempt"], "params": dict(c["params"]), "outcome": outcome,
                              "run_s": run_s, "note": note, "frames": self.frames, "ended": _now()})
        if outcome == "success":
            c["done"], c["result"] = True, f"success at attempt {c['attempt']}"
        elif c["slots_used"] >= self.budget:
            c["done"], c["result"] = True, "failed: budget used"
        self._save()

    def can_propose(self):
        c = self.case
        return (c is not None and not c["done"] and len(c["attempts"]) == c["attempt"]
                and c["attempts"][-1]["outcome"] == "fail" and c["slots_used"] < self.budget)

    # --- decision ------------------------------------------------------------------------------------
    def _history(self):
        """Earlier attempts of this case and what was decided after each (the last attempt is the one in the frames;
        an invalid proposal on it is listed too, so the model does not repeat it)."""
        out = []
        for a in self.case["attempts"]:
            line = (f"- attempt {a['attempt']}: settings {self._fmt(a['params'], self.case['start_params'], model=True)} "
                    f"(relative to the start), outcome {a['outcome']}")
            for d in self.case["decisions"]:
                if d["after_attempt"] == a["attempt"]:
                    line += f"; then proposal {d.get('edit')}: {'accepted' if d['verdict']['ok'] else 'REJECTED'} " \
                            f"({d['verdict']['reason']})"
            out.append(line)
        return out

    def _fmt(self, p, origin=None, model=False):
        """Settings as text. model=True: in the model's own direction (EditSpec.sign), so the history it reads
        matches what it proposed; otherwise the real values (GUI, logs)."""
        o = origin or {}
        sg = lambda n: self.space.specs[n].sign if model else 1.0  # noqa: E731
        return ", ".join(f"{n}={(p[n] - o.get(n, 0.0)) * self.space.specs[n].scale * sg(n) + 0.0:+.3g}"
                         f"{self.space.specs[n].unit}" for n in self.space.enabled)

    def _reference(self):
        ref = self.conf.get("reference_dir")
        if not ref or not Path(ref).is_dir():
            return None
        files = sorted(p for p in Path(ref).glob("*.jpg") if not p.stem.endswith("_crop"))
        return [{"img": cv2.imread(str(p)), "label": p.stem} for p in files[: int(self.conf.get("max_reference", 3))]]

    def decide(self):
        """One correction proposal for the failed attempt (blocking: a network call for vlm). Applies it if valid.
        -> the decision record."""
        if not self.can_propose():
            raise RuntimeError("no proposal possible now (attempt not failed, case done or budget used)")
        c = self.case
        k = c["slots_used"] + 1
        ddir = self.dir / f"decision_{k}"
        ddir.mkdir(exist_ok=True)
        rec = {"decision": k, "after_attempt": c["attempt"], "method": c["method"], "params_before": dict(c["params"]),
               "started": _now()}
        t0 = time.monotonic()
        n_frames = None
        if c["method"] == "fixed":
            proposal = fixed_order_proposal(self.conf.get("baseline_order") or [], k - 1)
            rec["raw"] = json.dumps(proposal)
        else:
            vc = self.conf.get("vlm") or {}
            frames = self.select_frames()
            n_frames = len(frames)
            shown = [{"img": downscale(cv2.imread(f["path"]), int(vc.get("max_side", 1024))),
                      "crop": cv2.imread(f["crop"]) if f["use_crop"] else None,
                      "label": f"t = {f['t']:.1f} s after Start, hand {f['hand'] or '?'} ({f['why']})"}
                      for f in frames]
            parts = vlm.build_prompt(self.conf.get("task", ""), self.space.describe(c["params"], c["start_params"]), self._history(),
                                     shown, self._reference())
            rec["frames"] = [f["path"] for f in frames]
            rec["prompt_sha"] = vlm.prompt_digest(parts)
            self._dump_prompt(ddir, parts)
            timeout = float(self.conf.get("decision_timeout_s", 30))
            try:
                raw, _ = vlm.call(parts, vc, timeout)
                rec["raw"] = raw
                proposal = vlm.parse(raw)
            except Exception as e:  # noqa: BLE001  timeout, HTTP error, unparsable: an invalid proposal
                proposal, rec["error"] = None, f"{type(e).__name__}: {e}"
            if time.monotonic() - t0 > timeout:
                proposal, rec["error"] = None, rec.get("error") or f"decision took more than {timeout:g} s"
        rec["latency_s"] = round(time.monotonic() - t0, 2)
        rec["proposal"] = proposal
        rec["edit"] = (proposal or {}).get("edit") if isinstance(proposal, dict) else None
        v = (validate(self.space, c["params"], proposal, c["tried"], n_frames) if proposal is not None
             else validate(self.space, c["params"], "invalid", c["tried"]))
        if proposal is None:
            v.reason = rec.get("error", v.reason)
        rec["verdict"] = {"ok": v.ok, "abstain": v.abstain, "reason": v.reason}
        c["slots_used"] = k
        if v.ok and not v.abstain:
            c["params"] = v.params
            c["tried"].append(dict(v.params))
            c["attempt"] += 1
            self.frames = []
            rec["params_after"] = dict(v.params)
        elif v.abstain:
            c["done"], c["result"] = True, f"failed: {c['method']} abstained after attempt {c['attempt']}"
        elif c["slots_used"] >= self.budget:
            c["done"], c["result"] = True, "failed: budget used (last proposal invalid)"
        (ddir / "verdict.json").write_text(json.dumps(rec, indent=2, default=float))
        c["decisions"].append(rec)
        self._save()
        return rec

    @staticmethod
    def _dump_prompt(ddir, parts):
        lines, n = ["[system]", vlm.SYSTEM, ""], 0
        for kind, v in parts:
            if kind == "text":
                lines.append(v)
            else:
                n += 1
                name = f"img_{n:02d}.jpg"
                cv2.imwrite(str(ddir / name), v, [cv2.IMWRITE_JPEG_QUALITY, 90])
                lines.append(f"<image {name}>")
        (ddir / "prompt.txt").write_text("\n".join(lines))
