"""Loads the trained point-track model and runs one prediction (torch; pixi `vision` feature).

Models (policy.model.module): deploy.policies.vn_transformer:Policy (packages/policy/model.py, train.py) and
deploy.policies.models.aina:AinaPolicy (AINA's network, aina_fit.py), both on origin/imitation_learning_force.
Checkpoint formats: a bare state_dict (policy_*.pt), {"model": state_dict, "opt", ...} (train.py's last.pt) or
{"model": state_dict, "mean", "std"} (aina_fit.py). Normalisation: per-axis mean/std over all training points;
the model sees (x - mean) / std and its output is unnormalised. Taken from policy.model.stats (a stats.pt) if set,
else from the checkpoint if it has them, else none (raw metres).
AINA options (imitate-il aina_fit.py, 2026-12-11): policy.model.keypoints may name a hand subset (palm / tips / all8,
kinematics.hand_points.KEYPOINT_SETS); policy.model.grasp: true = the grasp head (predict(..., with_grasp=True) also
returns the t_out grasp probabilities); policy.model.object_ids = points per object (e.g. [200, 300]) for a model
trained with object-ID codes. A checkpoint that records hand_idx / grasp / obj_id (aina_fit.py does) must agree.
Dec 13 checkpoints (imitate-il aina-fp-grasp-done-lag; deploy_changes_2026-12-13.md): the optional parts (MLP grasp
head, done head, grasp-state input, object labels) are read off the state_dict (AinaPolicy.variant), so station.yaml
only needs policy.model.grasp: true. predict(..., grasp_state=s) feeds the hand's grasp state (0 open, 1 closed,
2 unknown; ignored by models without that input); with_grasp returns (points, grasp p, done p or None).
Without a checkpoint (random weights) policy.model.grasp_head: mlp, done, grasp_input, object_labels build them.
"""
import importlib

import numpy as np
import torch

from deploy import config as cfg
from kinematics.hand_points import keypoint_indices

DEFAULT_MODEL = "deploy.policies.vn_transformer:Policy"


def _load(path, device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except Exception:  # noqa: BLE001  older checkpoints with pickled extras
        return torch.load(path, map_location=device, weights_only=False)


class PolicyCore:
    def __init__(self, model_conf, checkpoint, device=None):
        """model_conf: station.yaml policy.model. checkpoint: path (relative to packages/deploy/) or None
        (random weights: plumbing tests only)."""
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.hand_idx = keypoint_indices(model_conf.get("keypoints", 8))
        self.k = len(self.hand_idx)
        self.t_in, self.t_out = int(model_conf.get("t_in", 10)), int(model_conf.get("t_out", 30))
        self.grasp = bool(model_conf.get("grasp", False))
        obj_points = tuple(int(n) for n in (model_conf.get("object_ids") or ()))
        module, cls = model_conf.get("module", DEFAULT_MODEL).split(":")
        Model = getattr(importlib.import_module(module), cls)
        kwargs = dict(model_conf.get("kwargs") or {})
        if self.grasp:
            kwargs["grasp"] = True          # AinaPolicy only
        if obj_points:
            kwargs["obj_points"] = obj_points
        self.checkpoint, embedded, sd, path = None, None, None, None
        if checkpoint:
            path = cfg.resolve(checkpoint)
            sd = _load(path, self.device)
            if isinstance(sd, dict) and "model" in sd and isinstance(sd["model"], dict):
                if "mean" in sd and "std" in sd:
                    embedded = sd
                self._check_meta(sd, bool(obj_points))
                ck, sd = sd, dict(sd["model"])
                if "object_emb.weight" in sd and "object_ids" not in sd and ck.get("object_ids") is not None:
                    sd["object_ids"] = torch.as_tensor(ck["object_ids"]).long()
        if hasattr(Model, "variant"):       # AinaPolicy: the Dec 13 optional parts
            asked = {k: model_conf[k] for k in ("done", "grasp_input", "object_labels") if k in model_conf}
            if sd is not None:
                v = Model.variant(sd)
                if bool(v["grasp"]) != self.grasp:
                    raise ValueError(f"the checkpoint {'has' if v['grasp'] else 'has no'} a grasp head, station.yaml "
                                     f"policy.model.grasp is {self.grasp}")
                for k, want in asked.items():
                    if (bool(want) if k != "object_labels" else int(want)) != v[k]:
                        raise ValueError(f"station.yaml policy.model.{k}: {want!r}, the checkpoint: {v[k]!r}")
            else:
                v = {"grasp": (model_conf.get("grasp_head", "linear") if self.grasp else False),
                     "done": bool(asked.get("done")), "grasp_input": bool(asked.get("grasp_input")),
                     "object_labels": int(asked.get("object_labels", 0))}
                if v["grasp"] == "linear":
                    v["grasp"] = True
            kwargs.update(v)
            if not kwargs["grasp"]:
                kwargs.pop("grasp")
        self.has_done = bool(kwargs.get("done"))
        self.grasp_input = bool(kwargs.get("grasp_input"))
        self.model = Model(n_hand=self.k, t_in=self.t_in, t_out=self.t_out,
                           n_obj_points=int(model_conf.get("n_obj_points", 500)), **kwargs)
        if sd is not None:
            self.model.check_state_dict(sd)
            self.model.load_state_dict(sd, strict=True)
            self.checkpoint = str(path)
        self.model.to(self.device).eval()
        self.forward = getattr(self.model, "predict_points", self.model)
        if self.grasp and not hasattr(self.model, "predict_grasp"):
            raise ValueError(f"policy.model.grasp: {module}:{cls} has no grasp head")
        st = _load(cfg.resolve(model_conf["stats"]), "cpu") if model_conf.get("stats") else embedded
        self.mean = self.std = None
        if st is not None:
            self.mean = torch.as_tensor(st["mean"], dtype=torch.float32, device=self.device).reshape(3)
            self.std = torch.as_tensor(st["std"], dtype=torch.float32, device=self.device).reshape(3)
        self.normalised = self.mean is not None
        # warm up now: the first CUDA call takes ~0.5 s, which made policy_node's first tick fault on stale
        # observations (its executor is blocked meanwhile, so hand_state ages past hand.stale_s)
        n_obj = int(model_conf.get("n_obj_points", 500))
        rng = np.random.default_rng(0)
        for _ in range(2):
            self.predict(rng.normal(0.4, 0.1, (self.t_in, self.k, 3)), rng.normal(0.4, 0.1, (self.t_in, n_obj, 3)))

    def _check_meta(self, ck, obj_id):
        """The training settings a checkpoint records (aina_fit.py) against station.yaml policy.model."""
        if "hand_idx" in ck and tuple(int(i) for i in ck["hand_idx"]) != self.hand_idx:
            raise ValueError(f"checkpoint trained on hand points {list(ck['hand_idx'])} ({ck.get('hands')}), "
                             f"station.yaml policy.model.keypoints gives {list(self.hand_idx)}")
        if "grasp" in ck and bool(ck["grasp"]) != self.grasp:
            raise ValueError(f"checkpoint grasp head {bool(ck['grasp'])}, station.yaml policy.model.grasp {self.grasp}")
        if "obj_id" in ck and bool(ck["obj_id"]) != obj_id:
            raise ValueError(f"checkpoint object-ID codes {bool(ck['obj_id'])}, station.yaml policy.model.object_ids "
                             f"{'set' if obj_id else 'not set'}")

    @torch.no_grad()
    def predict(self, hand_hist, obj_hist, with_grasp=False, grasp_state=None):
        """hand_hist (t_in, K, 3), obj_hist (t_in, M, 3) in metres, oldest first, no NaN. grasp_state: the hand's
        grasp state for grasp_input models (0 open, 1 closed, 2 unknown; None = 2), not normalised.
        Returns (t_out, K, 3) future hand points in metres; with_grasp: (points, (t_out,) grasp probabilities or
        None without a grasp head, (t_out,) done probabilities or None without a done head)."""
        h = torch.as_tensor(np.asarray(hand_hist, np.float32), device=self.device)[None]
        o = torch.as_tensor(np.asarray(obj_hist, np.float32), device=self.device)[None]
        if self.mean is not None:
            h, o = (h - self.mean) / self.std, (o - self.mean) / self.std
        if self.grasp_input:
            s = torch.tensor([2 if grasp_state is None else int(grasp_state)], dtype=torch.long, device=self.device)
            y = self.forward(h, o, grasp_state=s)
        else:
            y = self.forward(h, o)
        if self.mean is not None:
            y = y * self.std + self.mean
        pts = y[0].cpu().numpy().astype(np.float64)
        if not with_grasp:
            return pts
        g = self.model.predict_grasp() if self.grasp else None
        d = self.model.predict_done() if self.has_done else None
        return (pts, None if g is None else g[0].cpu().numpy().astype(np.float64),
                None if d is None else d[0].cpu().numpy().astype(np.float64))
