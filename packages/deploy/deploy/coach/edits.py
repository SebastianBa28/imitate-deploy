"""The VLM coach's skill edits: what may change, by how much, and the deterministic validator (no ROS, no Qt).

An edit is {"param": name, "steps": k}: the parameter moves by k * step (k a non-zero whole number, |k| <= max_steps).
Every parameter is one of PointTrackPolicy's live parameters (policy_node "set {json}"):
  close_above   grasp head threshold: the hand starts closing when the grasp flag's probability reaches it
  pre_offset_y  base-frame y shift of the palm target just before the grasp (policy.grasp.pre_offset), metres
  pre_offset_z  the same along z (+z = up), metres
The VLM coach and the fixed-order baseline use the same EditSpace and the same validate(); an invalid proposal
uses a correction slot (Task X brief, slide 9).
"""
from dataclasses import dataclass

FAILURES = ("success", "lateral_offset", "height_offset", "no_close", "other")
TOL = 1e-9


@dataclass(frozen=True)
class EditSpec:
    param: str
    step: float
    lo: float
    hi: float
    max_steps: int
    unit: str = ""
    scale: float = 1.0          # value * scale = what the VLM reads (e.g. metres -> cm)
    meaning: str = ""
    sign: float = 1.0           # -1: the proposal's direction is applied the other way round (and shown to the
                                # model in its own direction): for a parameter the model keeps correcting backwards


class EditSpace:
    def __init__(self, conf):
        """conf: config/vlm_coach.yaml's `edits` mapping + `enabled` list."""
        specs = {}
        for name, e in (conf.get("edits") or {}).items():
            specs[name] = EditSpec(name, float(e["step"]), float(e["lo"]), float(e["hi"]), int(e.get("max_steps", 1)),
                                   e.get("unit", ""), float(e.get("scale", 1.0)), e.get("meaning", ""),
                                   float(e.get("sign", 1.0)))
            if not specs[name].lo < specs[name].hi or specs[name].step <= 0 or specs[name].sign not in (1.0, -1.0):
                raise ValueError(f"edit {name}: need lo < hi, step > 0 and sign 1 or -1")
        self.specs = specs
        self.enabled = list(conf.get("enabled") or specs)
        unknown = [n for n in self.enabled if n not in specs]
        if unknown:
            raise ValueError(f"enabled edits {unknown} not defined under edits")

    def describe(self, params, origin=None):
        """Lines for the prompt: each enabled edit with its value, step and limits, in display units. origin: the
        case's start settings; values are then shown relative to it (so the numbers alone don't reveal a
        perturbation that was put in on purpose: the model has to see it)."""
        out = []
        for n in self.enabled:
            s = self.specs[n]
            o = 0.0 if origin is None else origin[n]
            f = lambda v: f"{(v - o) * s.scale * s.sign + 0.0:+.3g}{s.unit}"  # noqa: E731
            # relative: no range either (an asymmetric one would hint at the perturbation's direction)
            lim = (f"allowed range [{f(s.lo)}, {f(s.hi)}]" if origin is None else
                   "the validator rejects values past the robot's limits")
            rel = "" if origin is None else " (relative to this case's start)"
            out.append(f"- {n}: now {f(params[n])}{rel}; one step = {s.step * s.scale:.3g}{s.unit}; "
                       f"steps per edit 1..{s.max_steps} either sign; {lim}. {s.meaning}")
        return "\n".join(out)

    def apply(self, params, edit):
        s = self.specs[edit["param"]]
        new = dict(params)
        new[s.param] = round(params[s.param] + s.sign * int(edit["steps"]) * s.step, 9)
        return new


@dataclass
class Verdict:
    ok: bool
    reason: str
    params: dict = None          # the parameters after the edit (ok only)
    abstain: bool = False


def validate(space, params, proposal, tried, n_frames=None):
    """Deterministic checks of a proposal (dict parsed from the model, or the baseline's) against the edit space.
    params: the parameters in use; tried: list of parameter dicts already run in this case; n_frames: how many
    frames the model saw (evidence must cite them). -> Verdict."""
    if not isinstance(proposal, dict):
        return Verdict(False, "proposal is not a JSON object")
    failure = proposal.get("failure")
    if n_frames is not None:               # a VLM proposal: diagnosis + grounding
        if failure not in FAILURES:
            return Verdict(False, f"failure {failure!r} not one of {FAILURES}")
        ev = proposal.get("evidence_frames")
        if failure != "success":
            if not isinstance(ev, list) or not ev or not all(isinstance(i, int) and 1 <= i <= n_frames for i in ev):
                return Verdict(False, f"evidence_frames must list frame numbers 1..{n_frames}")
    edit = proposal.get("edit")
    if edit is None:
        return Verdict(True, "abstain", dict(params), abstain=True)
    if failure == "success":
        return Verdict(False, "diagnosed success but proposed an edit")
    if not isinstance(edit, dict) or set(edit) != {"param", "steps"}:
        return Verdict(False, 'edit must be {"param": name, "steps": k} or null')
    name, k = edit["param"], edit["steps"]
    if name not in space.enabled:
        return Verdict(False, f"param {name!r} not allowed (allowed: {space.enabled})")
    if isinstance(k, bool) or not isinstance(k, int) or k == 0:
        return Verdict(False, f"steps {k!r} must be a non-zero whole number")
    s = space.specs[name]
    if abs(k) > s.max_steps:
        return Verdict(False, f"|steps| {abs(k)} > max_steps {s.max_steps} for {name}")
    new = space.apply(params, edit)
    if not s.lo - TOL <= new[name] <= s.hi + TOL:
        return Verdict(False, f"{name} -> {new[name]:.4g} outside [{s.lo:g}, {s.hi:g}]")
    for t in tried:
        if all(abs(new[n] - t.get(n, float("nan"))) < 1e-6 for n in space.enabled):
            return Verdict(False, f"{name} -> {new[name]:.4g}: these settings were already run in this case")
    flipped = " applied with the opposite sign" if s.sign < 0 else ""
    return Verdict(True, f"{name} {params[name]:.4g} -> {new[name]:.4g} ({k:+d} steps{flipped})", new)


def fixed_order_proposal(order, slot):
    """The baseline: the slot-th edit of the predeclared list (0-based), whatever the attempt looked like;
    None (= abstain) once the list is used up."""
    if slot >= len(order):
        return {"edit": None}
    e = order[slot]
    return {"edit": {"param": e["param"], "steps": int(e["steps"])}}
