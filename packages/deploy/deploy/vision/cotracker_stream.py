"""CoTracker3 online on a live stream, one instance per camera (torch; pixi `vision` feature).

CoTracker3 online tracks in 16-frame windows that advance 8 frames at a time (as aina/track._track_online and
CoTracker's online_demo.py drive it): a window's call returns tracks up to its last frame, so plain online use
gives a new estimate only every 8 frames. speculative_every=n adds an estimate every n frames in between: the
frames since the current window start (a partial window, which the model pads with the last frame) are run and
the predictor's online state is restored afterwards, so the committed windows are unchanged. Speculative
estimates are as accurate as committed ones (replay_tracker.py --check-wrapper) but each costs a full window
call: on an RTX 4060 Ti a call is ~380 ms fp32 / ~240 ms bf16 for ~350 points (~120 ms of it the image
encoder), so two cameras at 10 Hz only fit commit-only in bf16.

All queries are on the first frame (start()). Frames are downscaled to max_side for tracking; query and result
pixels are in the caller's full-resolution coordinates. Loads from the local torch hub cache (no network).
"""
import os

import cv2
import numpy as np
import torch

DEFAULT_HUB = "~/.cache/torch/hub/facebookresearch_co-tracker_main"


def load_model(hub_dir=DEFAULT_HUB, device="cuda"):
    hub = os.path.expanduser(hub_dir)
    if os.path.isdir(hub):
        model = torch.hub.load(hub, "cotracker3_online", source="local")
    else:
        model = torch.hub.load("facebookresearch/co-tracker", "cotracker3_online")
    return model.to(device).eval()


class CoTrackerStream:
    def __init__(self, model, device="cuda", max_side=512, speculative_every=0, amp="bf16", support_grid=True):
        """model: CoTrackerOnlinePredictor (load_model). One CoTrackerStream per camera; the model's online state
        lives in the predictor, so give each camera its own model instance. speculative_every: frames between
        estimates inside a window (0 = only the committed window every 8 frames, 1 = every frame).
        amp: "bf16", "fp16" or None (fp32)."""
        self.model, self.device = model, torch.device(device)
        self.max_side, self.speculative_every, self.support_grid = max_side, int(speculative_every), support_grid
        self.amp = {"bf16": torch.bfloat16, "fp16": torch.float16, None: None, "none": None}[amp]
        self.S = model.model.window_len
        self.step = model.step
        self.frames = []          # downscaled frames (float tensors on device) from the current window start
        self.start_ind = 0        # absolute index of self.frames[0]
        self.n = 0                # frames seen

    def _prep(self, rgb):
        h, w = rgb.shape[:2]
        if self.scale < 1.0:
            rgb = cv2.resize(rgb, (self.sw, self.sh), interpolation=cv2.INTER_AREA)
        return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float().to(self.device)

    def _run(self, frames):
        video = torch.stack(frames)[None]
        with torch.autocast(self.device.type, dtype=self.amp, enabled=self.amp is not None):
            tracks, vis = self.model(video, add_support_grid=self.support_grid)
        return tracks.float(), vis

    @torch.no_grad()
    def start(self, rgb, uv):
        """First frame and its query pixels (M,2) in full-resolution coordinates."""
        h, w = rgb.shape[:2]
        self.scale = min(1.0, self.max_side / max(h, w))
        self.sw, self.sh = int(round(w * self.scale)), int(round(h * self.scale))
        self.m = len(uv)
        q = torch.as_tensor(np.asarray(uv, np.float32) * self.scale, device=self.device)
        q = torch.cat([torch.zeros_like(q[:, :1]), q], 1)[None]           # (1, M, 3), all on frame 0
        first = self._prep(rgb)
        self.model(first[None, None].expand(1, 2, -1, -1, -1), is_first_step=True, queries=q,
                   add_support_grid=self.support_grid)
        self.frames, self.start_ind, self.n, self.last_est = [first], 0, 1, 0
        self.uv0 = np.asarray(uv, np.float64)

    def _state(self):
        m = self.model.model
        clone = lambda t: None if t is None else t.clone()  # noqa: E731
        return (m.online_ind, m.online_coords_predicted, m.online_vis_predicted, m.online_conf_predicted,
                [clone(t) for t in m.online_track_feat], [clone(t) for t in m.online_track_support])

    def _restore(self, st):
        m = self.model.model
        (m.online_ind, m.online_coords_predicted, m.online_vis_predicted, m.online_conf_predicted,
         m.online_track_feat, m.online_track_support) = st

    @torch.no_grad()
    def push(self, rgb):
        """Next frame -> (uv (M,2) full-resolution pixels, vis (M,) bool) for this frame, or None when it has no
        estimate (between window calls, unless speculative_every says so)."""
        self.frames.append(self._prep(rgb))
        self.n += 1
        if len(self.frames) >= self.S:                    # a full window: commit it
            tracks, vis = self._run(self.frames[:self.S])
            self.frames = self.frames[self.step:]
            self.start_ind += self.step
            self._trim()
            return self._last(tracks, vis)
        if self.speculative_every <= 0 or (self.n - 1) - self.last_est < self.speculative_every:
            return None
        st = self._state()
        try:
            tracks, vis = self._run(self.frames)
        finally:
            self._restore(st)
        return self._last(tracks, vis)

    def _trim(self):
        """Keep the predictor's per-frame history to the last 2 windows: it grows with every frame and is copied
        on every call. Only frames from online_ind on are read again; all queries are on frame 0, which stays
        before the window after the shift (online_ind stays > 0), so the model's masks are unchanged."""
        m = self.model.model
        shift = m.online_ind - self.S
        if shift < self.S:
            return
        m.online_ind -= shift
        m.online_coords_predicted = m.online_coords_predicted[:, shift:]
        m.online_vis_predicted = m.online_vis_predicted[:, shift:]
        m.online_conf_predicted = m.online_conf_predicted[:, shift:]

    def _last(self, tracks, vis):
        self.last_est = self.n - 1
        uv = tracks[0, -1, :self.m].cpu().numpy().astype(np.float64) / self.scale
        return uv, vis[0, -1, :self.m].cpu().numpy().astype(bool)
