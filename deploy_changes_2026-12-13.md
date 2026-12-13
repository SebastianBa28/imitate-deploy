# What imitate-deploy needs to run the Dec 13 policies

Written 2026-12-13 from the imitate-il training session, for the Claude session working in `imitate-deploy`
(branch `control-fp`). It was checked against `origin/control-fp` at `c18142e`; `point_track.py` is unchanged on
`scripted-pick`.

The reference implementation is imitate-il branch `aina-fp-grasp-done-lag`, commit `6632c64`:
`packages/policy/aina_model.py` (class `AinaPolicy` at the bottom) and `packages/policy/metrics.py`
(`load_predictor`).

## Summary

The new checkpoints do not load in `deploy/policies/models/aina.py` today: the load is strict and the grasp head
has a different shape. Part 1 makes them load. Parts 2 and 3 use the two new signals (grasp state in, done flag
out). Part 4 is a parity test. Part 5 lists changes that are not needed to run the policies but address the
problems seen on the robot.

Nothing here has been run on the robot or in `sim_closed_loop.py`.

## The policies

All four are AINA on `RWR-Imitate/aina-fp` (revision `d7b7ee0c76`), robot base frame, metres, 10 Hz. Inputs: the
last 10 frames of the 3 palm keypoints (wrist, index knuckle, pinky knuckle: indices 5-7 of the 8 hand points,
`keypoints: palm`) and of the 500 object slots in tracker order (cube 0-199, tray 200-499,
`object_slots: ordered`). Outputs: 30 future frames of the 3 palm points and 30 grasp probabilities.

| Folder under imitate-il `packages/policy/policies/` | W&B run | Labels | Grasp state in | Done flag | Lag training |
|---|---|---|---|---|---|
| `.` (the folder itself) | `erky9tjs` | cube/box | no | no | no |
| `no_ids_l1/` | `8ull0sko` | no | no | no | no |
| `grasp_in_done/` | `497it90h` | no | yes | yes | no |
| `grasp_in_done_lag/` | `tf9hjs0p` | no | yes | yes | 0 to 0.5 s |

Each folder holds `aina_best.pt` (lowest trajectory error on validation), `aina_last.pt` and `aina_ep<N>.pt`.
The runs were still training when this was written. The folder is gitignored: copy the files to
`packages/deploy/checkpoints/` by hand.

A checkpoint is a dict:

| Key | Content |
|---|---|
| `model` | the state dict |
| `mean`, `std` | per-axis (3,) normalisation, as before: the model sees `(x - mean) / std`, its points come back as `y * std + mean` |
| `object_ids` | `None`, or a (500,) int tensor (0 cube, 1 tray) |
| `grasp_input` | bool; missing in the first two runs (= False) |
| `done_head` | bool; missing in the first two runs (= False) |

There are no `hand_idx`, `grasp` or `obj_id` keys, so `PolicyCore._check_meta` checks nothing for these files.

## Part 1: make the checkpoints load (`models/aina.py`, `core.py`)

The backbone is identical: 67 state-dict keys with the same names and shapes for `n_hand=3`. Only these differ.

| Weights in the new checkpoints | Shape | Deploy today |
|---|---|---|
| `grasp_head.0.weight` / `.0.bias` / `.2.weight` / `.2.bias` | (256,512) (256) (30,256) (30) | `grasp_head.weight` (30,512): one linear layer |
| `done_head.0.*`, `done_head.2.*` (done runs only) | same as the grasp head | absent |
| `grasp_emb.weight` (grasp-input runs only) | (3,192) | absent |
| `object_emb.weight` + buffer `object_ids` (labelled run only) | (2,192), (500,) | `policy.transformer.wobj.weight` (2,512), added inside the transformer |

What each one is in the reference model:

- **Grasp head:** `nn.Sequential(nn.Linear(512, 256), nn.ReLU(), nn.Linear(256, 30))` on
  `features[:, -n_hand:].mean(dim=1)`, sigmoid for the probability. Same input as the old head.
- **Done head:** the same module again, on the same input, as `done_head`.
- **Grasp state:** `nn.Embedding(3, 192)`. Its vector is added to the last `n_hand` tokens after the VN encoder
  is flattened to (B, 503, 192) and before the GPT. States: 0 open, 1 closed, 2 unknown.
- **Object label (labelled run only):** `nn.Embedding(2, 192)`, indexed by the (500,) `object_ids` buffer, added
  to the first 500 tokens at the same place (before the GPT). This is not the old `wobj` path.

The token additions, from the reference `forward`:

```python
# vn_repr_tokens: (B, 503, 192), objects first, hand last
if self.object_emb is not None:
    label = torch.zeros_like(vn_repr_tokens[:1])
    label[:, :NUM_OBJECT_POINTS] = self.object_emb(self.object_ids)
    vn_repr_tokens = vn_repr_tokens + label
if self.grasp_emb is not None:
    state = torch.zeros_like(vn_repr_tokens)
    state[:, -N_HAND:] = self.grasp_emb(grasp_state.long())[:, None]   # grasp_state (B,)
    vn_repr_tokens = vn_repr_tokens + state
features = self.policy(vn_repr_tokens)
```

Suggested approach: keep the old paths so the Dec 11 checkpoints (`lab_filter_palm_grasp.pt` and others) still
load, and pick the variant from the state dict's keys (`grasp_head.0.weight`, `done_head.0.weight`,
`grasp_emb.weight`, `object_emb.weight`) or from the checkpoint's `grasp_input` / `done_head` / `object_ids`.
`check_state_dict` tests for `grasp_head.weight` and has to learn the new key.

`PolicyCore.predict` then needs a grasp-state argument and a third return value (done probabilities, `(t_out,)`
or `None`). The grasp state is an integer and is not normalised.

## Part 2: feed the grasp state (`point_track.py`)

For the two grasp-input runs, pass the hand's current state with every prediction.

- **What to pass:** `1` if `self.g_closing` else `0`. The training label is 1 from the closing onset until the
  frame before the opening starts, which is what `g_closing` means. Use the commanded state now, not a delayed or
  measured one (the lag run was trained with the present state).
- **At Start:** 0 (the hand starts open).
- **State 2 (unknown):** the model was trained with the state hidden for 30 % of samples, so 2 is a valid input.
  Worth a config switch to run the policy without the feedback, for comparison.
- **Risk to test:** the model now sees its own decision, so it could latch open or closed. The offline metrics
  cannot show this; `sim_closed_loop.py` can.

The existing blending, `lead_steps`, hysteresis and grip ramp stay as they are.

## Part 3: use the done flag (`point_track.py`, `policy_node.py`)

The done head gives 30 probabilities. Index 0 is the next plan step. The label is 1 for frames at or past a
demo's last frame; every demo ends with the cube inside the tray footprint, the hand open and nearly still
(median 4 cm/s), a median 1.5 s after the release.

- **Signal:** `p_done[0]` of the newest plan (or the blended value at the current plan step, like the grasp flag).
- **Suggested stop rule:** stop (hold, then optionally `home`) when `p_done[0]` stays above a threshold for a few
  ticks AND the cube centre is inside the tray's xy footprint AND the hand is open. `_carry` already computes the
  footprint test.
- **Unknowns:** the threshold and tick count are untuned. The model was also trained on samples that continue a
  demo's last frame at rest, so it should hold still after finishing, but that is unverified in a closed loop.
- **Debug:** publish `done_p` in `/policy/debug` and `Action.info` next to `grasp_p`.

## Part 4: parity test

Repeat the 2026-12-11 check with the new interface: for the same hand history, object history and grasp state,
`PolicyCore.predict` must match imitate-il's
`metrics.load_predictor(path)(hand, obj, grasp_now)`, which takes batched arrays `(n,10,3,3)`, `(n,10,500,3)`,
`(n,)` and returns `(trajectory (n,30,3,3) in metres, grasp probability (n,30), done probability (n,30) or None)`.
Last time the points matched to 0.000 mm and the probabilities to under 3e-7.

## Part 5: not required to run, but aimed at the problems seen on the robot

Decide each with the user before building it.

- **Lag run needs no controller change:** keep the measured keypoints as history. It was trained on observations
  0 to 0.5 s old in plan time. With `time_scale` s the arm's 0.4-0.5 s is about 4.5 / s plan frames, so it is in
  range for any s of 1 or more.
- **History sampling under `time_scale`:** the history records every tick, so at `time_scale` s the model sees
  motion s times slower than in training. Recording a history frame every s ticks restores training speed. The
  object history must be sampled the same way.
- **Commanded-pose history (alternative to the lag run):** feed the previous targets instead of the measured
  keypoints, which matches training (a human hand goes where it intends). The policy then stops seeing the arm's
  real position, so plan time has to pause when the measured arm falls too far behind.
- **Failed-grasp retry:** hand fully closed but the cube does not move with the palm → open, back off, reset the
  histories. The data has no recovery demos, so the model cannot do this by itself.

## Facts for tuning

- Demo grasp onset: palm centroid to cube centre, median 6.5 cm (10th-90th percentile 5.2-8.3 cm).
- Demo palm speed: median 0.24 m/s.
- Cube start positions in the demos: x 0.26-0.69 m, y -0.26-0.31 m.
- Validation, first two runs (epochs 450-620): trajectory RMSE about 4.9-5.0 cm, grasp accuracy 0.935, close
  and open recall 1.0.
- Cost of a stale observation for the run without lag training (`no_ids_l1`): RMSE 4.68 cm fresh, 5.15 cm at
  0.2 s, 6.65 cm at 0.5 s; grasp accuracy 0.934, 0.920, 0.870.
