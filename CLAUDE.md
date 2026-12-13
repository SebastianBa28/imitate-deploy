# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

The robot station for an imitation-learning policy trained on human demos recorded with Meta Project Aria Gen2
glasses: ORCA v2 right hand + Franka Panda arm + Luxonis OAK-D Pro camera(s), a live object tracker, the policy
runner and a station GUI. This branch, `control-fp` (2026-12-10), starts from `control` at 8623d74 (the last state
before the chunk drawing, replan-every-N, goto/training-layout GUI, free wrist and tips IK) and replaces the CoTracker
object tracker with FoundationPose, to deploy a policy trained on FoundationPose-processed demos. It holds only what
nominal operation needs:

- `packages/deploy/`: ROS 2 nodes, policy runner and the dashboard server (pixi env).
- `packages/dashboard/web/`: the dashboard page (static, served by the station).
- `packages/kinematics/` (package `kinematics`, flat layout, numpy only, no ROS or torch): hand joint order/limits
  (`hand.py`), ROS topic/service names (`contract.py`), pose helpers (`transforms.py`, quaternions `(x, y, z, w)`,
  `T_a_b` maps b-frame points into frame a), the URDF parser (`urdf.py`, incl. `chain`/`chain_json` for the
  dashboard), ORCA FK (`orca_kinematics.py`, `orcahand_v2_right.urdf`), per-finger LM IK from 5 fingertip targets
  in the palm frame (`hand_ik.py`; palm frame: +z along fingers, +x index→pinky, +y out of the palm), the training
  data's 8 hand keypoints on the ORCA + hand mount + `RobotHand` (`hand_points.py`), and Panda FK
  (`arm_kinematics.py`, `panda_right.urdf` = a kinematics-only copy of the controller's `/paco/robot_description`;
  flange `right_link8` *is* `/right/arm/end_effector_pose`; only the dashboard's skeleton uses it).

Elsewhere (do not bring back here unless asked): `control` (the CoTracker station, with the later patches) and
`hard-coded` (control + scripted grasp, run recorder and analysis tools); the data pipeline (`packages/data`) on
`main`; the FoundationPose proof of concept (`tools/fp_live.py`, `fp_scene.py`, `fp_capture.py`) on
`foundationpose`, unrelated history (no merge base), ported here by hand. The branches `aina`, `in-scene`, `debug`,
`imitation_learning*` and `tele-op` were deleted on 2026-12-10: the calibration tools (`calib-cams`, `calib-handeye`),
diagnostic tools and training code that were on them are gone. Unit tests were removed on 2026-12-09 (the user's
choice).

The system was ported from rwr_system (ETH RWR course code), checked out at `~/rwr_system`. Look there for how
the hand and arm were driven before (`src/hand_control/hand_control_node.py`,
`experiments/run_keyboard_teleop_franka.py`).

## Environment: pixi (`packages/deploy/pixi.toml`)

ROS 2 Jazzy from RoboStack, `linux-64`. Installs `kinematics` (`imitate-kinematics`) and `deploy` as editable
packages. Envs: `default`, `hw` (orca_core, depthai; same solve group as default, so `hw` pins constrain it:
`uvicorn >=0.34.2,<0.35` because orca_core 0.5.2 requires it) and `station` (`hw` + `vision`: CUDA 12.8 torch from
PyTorch's cu128 index, transformers, pillow; own solve group). The station laptop has an RTX 5060 (needs CUDA ≥ 12.8
builds).

- **Use `pixi run --as-is -e <env> ...`**: pixi re-validates the editable packages on every run and can stall
  (network). Run `pixi install -e <env>` only after changing `pixi.toml`, and commit `pixi.lock` with it.
- `franka_msgs` (the arm controller's `FrankaState`: robot mode + errors) isn't in RoboStack: a messages-only copy is in
  `packages/deploy/ros_msgs/franka_msgs` (multipanda's layout, from `~/rwr_system/third_party/franka_msgs`; decoding
  checked against the live arm: `o_t_ee` = `/right/arm/end_effector_pose`). Build once per env with
  `pixi run --as-is -e station build-msgs` (colcon → `ros_msgs/install`, sourced by `config/station_env.sh`).
  The GUI header's "Arm: <mode>" light reads it (green move, red reflex/errors, amber user stopped/recovery,
  blue guiding, grey idle/no data; tooltip = current + last motion errors; mode changes go to the event log, `ctx.events`, no longer shown).
- `fastapi-core` (not `fastapi`, which adds the CLI and OpenTelemetry) is pinned `<0.165.1`: 0.165.2 imports
  `opentelemetry.logs`, which is broken in conda-forge's opentelemetry-api 1.45.x (Dec 2026).
- **`pixi install -e station` can fail building `imitate-deploy`** (`ModuleNotFoundError: filelock` / `httpcore2`
  from `kernels/__init__.py`): the installed `kernels` package registers a setuptools `egg_info.writers` entry point
  that imports huggingface_hub before pixi has installed its new dependencies. Fix: `uv pip uninstall --python
  .pixi/envs/station/bin/python kernels`, then `pixi install -e station` again (it reinstalls kernels).
  The same happens with `-e pose` (`.pixi/envs/pose/bin/python`).
- **`pose` env**: FoundationPose's extensions are pip-built into it with `--no-deps` (`build-fp`) against its torch;
  a torch upgrade breaks them (`_nvdiffrast_c...so: undefined symbol`): rebuild with `FORCE=1 pixi run -e pose
  build-fp`. `pixi install -e pose` keeps them (checked 2026-12-10).

## Commands (`cd packages/deploy`; tasks set `ROS_DOMAIN_ID` themselves)

```bash
pixi run --as-is -e pose real-fp          # hand + camera(s) + FoundationPose tracker + policy + GUI (domain 7, real Franka)
pixi run --as-is -e station real-vision   # the same with vision.backend: cotracker (the station env has no FoundationPose)
pixi run --as-is -e hw real               # the same without the tracker; the hand moves to neutral on startup
pixi run --as-is -e hw real calibrate:=true   # recalibrate the hand (fingers sweep full range)
ROS_DOMAIN_ID=7 pixi run --as-is -e hw ros2 topic echo --once /right/arm/end_effector_pose   # arm link check
```

Launch options (`launch/robot.launch.py`): `station:=false`, `policy:=false`, `calibrate:=true`,
`tracker:=true|false` (default `auto` = `vision.enabled`; which tracker = `vision.backend`). Everything runs against the real hardware (no mock
nodes). No linter, formatter or tests are configured.

## Deploy architecture (`packages/deploy/`)

- Each node is its own process (`python -m deploy.nodes.<x>`): `hand_node` (ORCA via `deploy/hw/orca.py`,
  orca_core config `hand.config` = `config/orca/config.yaml`; orca_core writes `calibration.yaml` next to it,
  gitignored), `oak_node` (the cameras in `cameras.use`, via `deploy/hw/oak.py`), `tracker_node`, `policy_node`,
  and the station server (`deploy.station.server`). The arm controller runs on the NUC. Which nodes run, with which
  parameters, is defined once in `deploy/components.py` (ROS-free; `camera_names(conf)` = `cameras.use`, else all
  of `contract.CAMERAS`), used by the launch file and the server.
- All topic names come from `kinematics.contract`; all rates, limits, workspace, calibration files and paths from
  `config/station.yaml` (`deploy/config.py`; override the whole file with `IMITATE_DEPLOY_CONFIG=/path.yaml`, relative
  paths also against `packages/deploy/`). A config file may begin `extends: station.yaml` and hold only the keys that
  differ (nested mappings merged key by key, lists/values replaced): e.g. `config/station_palm_grasp.yaml`.
  Don't hardcode either in nodes.
- Topics carry radians; `hand.py` tables are degrees with `*_RAD` arrays derived from them. Joint order is
  `hand.JOINT_NAMES` (17 joints, same as orca_core's `joint_ids`).
- **`policy_node` is the only node that commands the robot.** Commands on `/policy/command`:
  `start | preview | stop | reset | home`; statuses `idle | preview | running | homing | fault`.
  - **preview**: the policy runs on the measured state; targets go to `/policy/action_hand|arm` and `/policy/debug`
    only. No arm controller needed. **start** (from idle/fault only; stop a preview first): every action also goes
    to `/right/hand/command` and `/right/arm/end_effector_pose_cmd`. **home**: hand to `hand.NEUTRAL`, arm to
    `arm.home` (measured flange pose, 2026-12-10).
  - Every action: hand clamped to the ROMs, arm target clipped to `arm.workspace`. **No step, speed or lead limit**
    (user's explicit choice, 2026-12: the hand is responsive and current-limited; the arm controller (MPC on the
    NUC) handles far targets). Don't add limits back without asking.
  - Start/home refuse when no node other than the station (`"station"`, the dashboard bridge) subscribes to the
    arm command topic, or the arm pose's frame isn't `world`. Stale hand/arm (`*.stale_s`) or object points
    (`vision.stale_s`), or a policy exception → `fault`.
  - For the dashboard: `/policy/state` (latched JSON at 1 Hz and on change: status, message
    `"<cmd>: ok|<reason>"`, steps, plugin, uses_arm, home_configured), `/policy/action_*` every tick while
    previewing/running/homing, `/policy/metrics` (latency_ms, loop_hz, obs_age_ms.*, hand_clip_deg, arm_clip_mm,
    `policy.<Action.info>`). `/policy/debug` (JSON per tick: the policy's `debug` dict + the command after the clip).
- **Policies**: subclass `deploy.policies.base.Policy` (`reset(obs)`, `act(obs) -> Action`, optional
  `needs_object_points`, `debug` dict, `Action.info` numbers for the dashboard) and set `policy.plugin` +
  `policy.checkpoint` in `station.yaml`. Rate `policy.hz` = 10 (the training data's rate).
- **Trained policy** (`deploy/policies/point_track.py:PointTrackPolicy`): each tick robot keypoints
  (`RobotHand.keypoints`, optionally human-sized via `policy.hand_scale`) + the object slots picked at Start
  (forward-filled when lost) → last `t_in` ticks → `PolicyCore.predict` (`policies/core.py`, torch;
  `policy.model.module` = `deploy.policies.vn_transformer:Policy` (train.py, `policy_*.pt`) or
  `deploy.policies.models.aina:AinaPolicy` (AINA's network, CC-BY-NC, `aina_*.pt` with mean/std inside);
  checkpoints load strictly) → `TemporalEnsembler` (`chunking.py`; `chunk.time_scale` plays plans that many times
  slower, and `window_s`, `k`, `ramp_s`, `replan_every` count in plan time (scaled with it; `lookahead_s` stays real
  seconds), for the arm controller's lag: measured 2026-12-11 the arm followed at ~1/5 of training speed, 63 mm
  median gap; before its step 1 a new plan eases from the measured keypoints) → `RobotHand.solve`: the palm triangle (wrist +
  knuckles, at the current finger abduction) gives the palm pose; the flange pose puts the palm there through
  `arm.T_flange_mount` at the wrist's **measured** angle, so the arm takes the palm's whole orientation; the ORCA
  wrist is **fixed** (always commanded at `retarget.wrist_deg` = −37 since 2026-12-10, also `hand.NEUTRAL` and the orca config's neutral; no wrist/arm pitch
  split since 2026-12-09); fingertips → HandIK. Feeding the robot's own keypoints back holds the flange exactly. Only `policy.model.frame: robot`. Refuses to load
  without a checkpoint unless `allow_random_weights`; Start refuses with fewer than `policy.min_valid` tracked points
  per object. Checkpoints in `checkpoints/` (gitignored): `policy_best.pt`, `aina_best.pt`, `*_rotated.pt`.
- **Dec 10 fingertip policies** (in use; spec = `deploy_fingertip_policies.md` on the USB stick, not in the repo):
  AINA, `keypoints: 5`, trained on FoundationPose object points. `checkpoints/fp_overhead_tips_aina_ep1900.pt`
  (default, 76 % kinematic pre-grasp success) or `fp_final_tips_aina_ep200.pt`; their `aina_best.pt` (copied as
  `tips_aina_best.pt` = fp_final, `wrist_aina_best.pt` = fp_overhead, both fingertip models) scored worse. What the
  5-fingertip path does: `object_slots: ordered` (the tracker's 500 mesh slots as they are; Start needs all valid);
  `chunk.mode: player` (`chunking.ChunkPlayer` execute 5 / anchor 5 / cross 3, our reading of the training repo's
  `palm_track.py`, which we don't have); `RobotHand.solve_tips` (Kabsch fit of the hand's fingertips at the last
  command onto the targets → palm pose, rotation limited to `retarget.tips_max_rot_deg` per tick from the measured
  palm, fingers by HandIK in that frame; the arm moves); `safety.tip_floor_z` −0.005 (table ≈ −0.015 in the data);
  `carry` pre-grasp detector (`phase: approach|pregrasp|attach|carry|released` in the policy message; `attach: true`
  moves the cube points with the palm while carried, off by default); Home for 5-keypoint/player = the home pose
  directly. GUI overlay "Policy plan" (camera card) draws `/policy/debug` `chunk`/`target`. `ChunkPlayer` matches
  `palm_track.py` on `origin/retarget/human-to-orca` (5/5/3: same anchoring and cross-fade weights; that one also
  has wait-until-reached without cross-fade and `slowdown`). Open: the parity test against the training repo's
  `metrics.load_predictor` for these fingertip checkpoints (done for the palm + grasp and object-ID models, see below), grasp/carry/release untested.
- **Palm + grasp policies** (2026-12-11; `IMITATE_DEPLOY_CONFIG=config/station_palm_grasp.yaml`): AINA trained in the
  imitate-il repo with `IL_HANDS=palm IL_GRASP=1` (`checkpoints/lab_filter_palm_grasp.pt`, run
  `lab_filter_palm_grasp`; earlier `lab_hold_palm_grasp`, rubiks-lab-hold). Inputs: the 3 palm keypoints (wrist, index/pinky knuckle; indices 5-7,
  human-sized) + the 500 ordered object slots; outputs (30, 3, 3) palm points and (30,) grasp probabilities. The grasp
  flag is the dataset's `observation.grasp` with `grasp_source: hand` = 1 from the closing onset to the last frame
  before the opening (demos: on for ~2.1 s, palm centroid ~8.3 cm from the cube centre at onset).
  `policy.model.keypoints: palm` (also `tips` / `all8` / 5 / 8; `kinematics.hand_points.keypoint_indices`), `grasp:
  true`; `object_ids: [200, 300]` loads `IL_OBJ_ID` models. `PolicyCore` checks the checkpoint's recorded `hand_idx` /
  `grasp` / `obj_id` against station.yaml; `predict(..., with_grasp=True)`. In `PointTrackPolicy` the flag goes
  through a second ChunkPlayer/TemporalEnsembler with the points' timing (no anchoring; `policy.grasp.lead_steps`
  reads ahead), a hysteresis (`close_above` 0.6 / `open_below` 0.4; not `on`/`off`: YAML booleans) drives a grip ramp
  (`close_s` / `open_s`) between the `open` and `closed` postures (defaults: the sim's OPEN and "fist", 823f0e0,
  untested on the ORCA); `RobotHand.solve_palm` puts the palm on the predicted triangle (measured palm fed back holds
  the flange exactly). `carry.trigger: grasp` = fully closed starts the carry phase. Metrics `grasp_p`, `grasp_on`,
  `grip`; the phase message adds `hand open|closing|closed|opening`; the "Policy plan" overlay draws palm plans.
  Checked on the training machine (2026-12-11): deploy `PolicyCore` = imitate-il `metrics.load_predictor` (points
  0.000 mm, grasp probabilities < 3e-7; also an `IL_OBJ_ID` model), a kinematic closed loop (objects held still)
  closes at 9-10 cm palm-cube, then lifts. Not run: `gui_check.py`, the real robot.
- **Pick and place from one Aria demonstration** (branch `scripted-pick`, 2026-12-11; no learned model;
  `IMITATE_DEPLOY_CONFIG=config/station_scripted.yaml`): `tools/extract_skill.py DATASET --episode N` turns one demo into
  `config/skill_aria.yaml` (palm tilt and finger direction at the grasp, approach direction, carry height, where the cube
  ends up in the tray; all relative to cube / tray); `deploy/policies/scripted_pick.py:ScriptedPickPolicy` puts it on the
  cube and tray where they are now (poses = rigid fit of `config/meshes/*_points.npy` to the FoundationPose slots) and
  runs detect → approach → grasp → lift → check (tracked cube still on the table = missed: reopen in place, plan again from there; re-register first if the tracked cube drifted > `retrack_m`, as the hand drags its tracked pose 1-3 cm while covering it) → place → verify. The arm settles 6-13 mm / 3-10 deg off its command
  (steady, after 1-2 s of lag; 2026-12-12), 3-4 cm at the grasp point ~20 cm out: `aim` stops 4.5 cm before the cube and corrects until the grasp point is within 5 mm, `descend` keeps that correction (same for transport → place); `tools/capture_grasp.py` saves camera frames + state during descend/close for checking the aim. Fingers: the robot's own
  preset, `config/scripted_grasp.yaml`. Required comparison: `config/station_fixed.yaml` (fixed waypoints from
  `tools/trials.py nominal`). Trial table: `tools/trials.py label|table`. Offline: `python tools/scripted_dryrun.py` (logic,
  geometry, reach; not the physical grasp). policy_node: the policy can command the tracker (`tracker_command`), skip the
  stale-points check (`checks_objects_itself`), end a run (`finished`) and is told of stops (`ended`). The task's rules:
  `Untitled presentation.pdf` in the folder above the repo. Other objects: `config/station_scripted_tin.yaml` (tin can
  into a metal bowl, skill from `datasets/imitate-demo` episode 2, gitignored, from the HF dataset RWR-Imitate/imitate-demo;
  `extract_skill.py --objects tin,bowl --slots "tin can,metal bowl" --round --static-tray`; `round` = no faces, the
  preferred finger direction); `station_scripted_tin_tray.yaml` = tin into the cardboard tray, no demo of the pair:
  grasp + lift from the tin demo, place from the cube demo (`skill_aria_tin_tray.yaml`, combined by hand); `station_scripted_cube_bowl.yaml` = the
  reverse (cube demo's grasp + lift, tin demo's place; imitate-demo episode 4 is a real cube+bowl demo, kept aside to
  compare with). Switch in the GUI: Policy card "Task" = `station.profiles` (label -> config); policy_node
  and the tracker take `profile <config>` (idle only; the tracker keeps its networks, ~5-11 s), then Track objects.
  **Pour** (2026-12-13, `config/station_scripted_pour.yaml`, `policy.scripted.task: pour`): a Red Bull can
  (`config/meshes/redbull.*`, = the dataset's slots) picked from the side, tilted over the metal bowl, put back where it
  stood; skill `config/skill_pour.yaml` from `extract_skill.py --pour` (imitate-demo episode 5, copy with it in
  `datasets/imitate-demo-dec13`; frame B = bowl centre, x towards the can). After `check`: to_pour → pour → hold → unpour
  → return → put_down → release → retreat (back along the approach) → verify. `deploy/policies/pour.py` `PourPlanner`
  searches `pour.variants` (grasp turned about the can, pour about the bowl) with workspace/table/bowl checks + Panda IK
  (`min_margin_deg` 15 = the corrections' reach; planning runs in a thread, phase `plan`). `pour.style`: `demo` (the
  demo's palm path) or `wrist` (default: the can tipped about joint 7's direction; 26/46 layouts vs 30, but also with
  the can left of the bowl; bigger arm motion).
  Offline: `tools/pour_reach.py` (the policy in scripted_dryrun's simulation, 46 layouts: 30 pour; never with the can
  left of the bowl). Grasp = the tin's preset (not recorded for the can). Episode 5's bowl slots are NOT
  `bowl.obj`'s (a different mesh). The tools need pyarrow (no pixi env has it): `uv run --no-config --with
  'numpy<2.3' --with pyarrow --with pyyaml --with scipy python -I tools/...`.
- **Human-like retargeting** (ported 2026-12-10 from `origin/retarget/human-to-orca`, `imitate_common` → `kinematics`;
  that branch's `packages/retarget/README.md` has the measurements): `policy.hand_scale.file:
  config/retarget/hand_scale.json` = knuckle-anchored `HandScaler` (palm 0.92, fingers 0.85–1.02, human knuckles;
  Aria fits one skeleton for every wearer), so the model sees human-sized fingertips. `policy.retarget.fingers:
  human` = `kinematics/retarget.py` `HumanToOrca.solve_in_palm` (our addition: the palm from `solve_tips`' fit)
  solves the fingers: human ranges (`HUMAN_ROM_DEG`), rest/smoothness pulls, `ThumbPrior`
  (`config/retarget/thumb_prior.json`) + `ThumbCurl`; `plain` = HandIK alone. `HandIK` gained per-call limits,
  posture reference and aux (bone) targets, `OrcaHand.finger_points_jac`. Not ported: `ArmHandIK` (whole-body
  24-joint IK, the spec's option B), the 21-landmark tools. With human ranges the ORCA's own neutral pinky spread is
  unreachable (~6 mm tip error holding neutral).
- **FoundationPose tracker** (`vision.backend: foundationpose`, the default here; `deploy/nodes/fp_tracker_node.py` +
  ROS-free `deploy/vision/fp_tracker.py`, ported from the `foundationpose` branch's `tools/fp_live.py`): same four
  topics as the CoTracker node below, so policy_node and the GUI are unchanged. Frames from oak_node's topics (it
  never opens a camera). `init`: Grounding DINO + SAM 2 masks (the segmenter sits on the CPU and visits the GPU only
  to segment: registration needs ~5 GB of the 8 GB), then `FoundationPose.register` of `config/meshes/<object>.obj`
  (`vision.fp.objects`, one per prompt, in order); symmetric objects (cube 24, tray 2) are turned mesh-z-up
  (`canonical_pose`) so slots stay on the same faces. Then every newest frame (≤ `vision.fp.max_fps`): `track_one`
  per camera/object, fit = share of the rendered object confirmed by depth, multi-camera fit-weighted fusion.
  Published: the fixed slots `config/meshes/<object>_points.npy` (from `tools/sample_mesh_points.py`: FPS over the
  surface without the bottom face, 200 + 300) moved by the pose: every slot always valid (far side too; NaN only if
  not registered, or `drop_weak`). "lost" = best fit < `fit_min` for `vision.lost_s`; FoundationPose keeps a pose, so
  re-`init` by hand. Metrics add `fit.<prompt>` (shown on Live values). Measured on a replayed clip: ~20 Hz, 48 ms per frame for
  both objects, cube jitter ~0.15 mm. Needs the `pose` env: CUDA 12.8 toolkit + FoundationPose's extensions
  (nvdiffrast, pytorch3d, `mycpp`; `pixi run -e pose build-fp`), FoundationPose cloned at `third_party/FoundationPose`
  (`FP_ROOT`, gitignored, weights in its `weights/`). Its modules resolve paths from their own files (no chdir).
- **CoTracker tracker** (`vision.backend: cotracker`; `deploy/nodes/tracker_node.py` + ROS-free `deploy/vision/`): on `init` (`/tracker/command`,
  dashboard "Track objects") Grounding DINO + SAM 2 (`segment.py`) on each tracked camera's latest frame, then
  `queries.init_queries`: fixed slots per object (`vision.n_points` = [200 cube, 300 tray] = 500, the dataset
  layout), sampled inside the masks where depth is valid (+ cross-camera queries with two cameras). One
  `CoTrackerStream` per camera (CoTracker3 online, bf16, commit-only = an estimate every 8 frames). Frames are
  tracked on common ticks at `vision.tracker.fps` (`schedule.TickScheduler`: missed frames worked through after a
  window call, dropped beyond `max_lag_s`). Each estimate is lifted with depth (`camera_model.load_cameras`:
  `cam_world_calib.json` = per camera T_world_cam, K, distortion, depth correction; `world_base_calib.json` =
  T_base_world) and fused per slot (`fusion.py`). Publishes `/tracker/object_points` (PointCloud2, robot base
  frame, NaN = not tracked now), `/tracker/metrics` (per tick; the bridge charts `compute.*`, `valid.*`, lag,
  dropped, published, two_view, disagree) and `/tracker/state` (latched: status, message, cameras, prompts, report).
  `vision.cameras: [oak_1]` = single view (closer to the egocentric training data).
- **Station GUI** (`deploy/station/`, PySide6 + pyqtgraph; `python -m deploy.station.app`, started by the launch
  file, `station:=false` skips it; closing it leaves the nodes running). `bridge.py` (`StationBridge`, node name
  `"station"`) on a SingleThreadedExecutor thread fills ROS-free buffers (`buffers.SeriesStore`,
  `monitor.HealthBoard`, `bridge.EventLog`, `latest_image`, `latest_objects`); a QTimer at `station.gui_hz`
  refreshes the cards on screen. Layout = the old web dashboard's card grid (Policy | Cameras | Arm, Topic health (2 rows) | Arm | Hand, Topic health | Live values; the Events and Metrics cards were removed 2026-12-12; Live values = `views/live.py`: wrist error cmd vs measured, tracker fits, tracker lag, grasp p + mode, numbers only) in a scroll area under a fixed header (pills, E-STOP); look in `theme.py` (old palette + helpers: legend, readout, pill, segmented, mini_chart). `context.StationContext` = what panels get (conf, buffers, `cams` =
  `CameraModel` per camera in use, `robot_hand`, `prompts`, `run_command(target, cmd)` on worker threads).
  Panels = `views/*` `StationCard` subclasses placed by `app.CARDS` ("module:Class" -> grid cell; a missing module
  shows a placeholder): Control (policy Preview/Start/Stop/Home/Reset, Start/Home confirm; tracker; hand torque/estop),
  Cameras (`views/cameras.py`, overlays from `overlays.py`: `@overlay("Name") def fn(cam, data) -> [Points |
  Marker | Polyline]`, `project_base(cam, P_base)`; first ones: object points, centroids, robot keypoints),
  Robot 3D + Hand (`views/robot3d.py`, `views/hand.py`, FK in `robot_model.py` + `kinematics.urdf.link_frames`,
  meshes `packages/deploy/assets/robot/meshes.{bin,json}`), Topic health. Esc anywhere / the top E-STOP =
  policy stop + hand estop (disconnects the hand until hand_node restarts).
  - Test without hardware: `cd packages/deploy && ROS_DOMAIN_ID=46 pixi run --as-is -e station python
    tools/gui_check.py --policy --out DIR` (fake_station + policy_node in preview + hidden GUI screenshot, PASS/FAIL
    table); `tools/fake_station.py` alone fakes hand, arm, camera, tracker (refuses domains 0/7).
    `app.py --screenshot PATH --after S` renders hidden (`WA_DontShowOnScreen`; Qt `offscreen` has no OpenGL).
  - The web dashboard (`packages/dashboard/web`, `station/server.py`, `camera.py`, fastapi deps) is no longer
    launched; delete it once the GUI is confirmed on the robot.

- **Run debugging tools** (2026-12-12, `packages/deploy/tools/`): `record_run.py` (read-only recorder: arm command
  vs measured, `/policy/debug|metrics|state`, object points; stop with `touch <out>.npz.stop`), `grasp_timing.py`
  (per grasp onset: measured vs target palm -> cube distance, the raw plan's own close point, arm lag),
  `sim_closed_loop.py` (the real policy against an `ideal` or `fitted` (delay, speed limit, offset) arm on a
  recorded scene, `--sweep` over the ensemble settings; no ROS). `PointTrackPolicy.debug` carries `palm_now`,
  `target_center`, `obj_centers`, `grasp_plan` for them.

## ROS networking (hard-won, keep)

- **Franka controller**: multipanda_ros2 in Docker (`multipanda-container`) on the NUC `172.16.0.254`, ROS 2
  **Humble**, **CycloneDDS**, **`ROS_DOMAIN_ID=7`**, `--network host`. Topics `/right/arm/end_effector_pose` (~30 Hz)
  and `/right/arm/end_effector_pose_cmd`, PoseStamped in frame **`world`**; arm joints on `/paco/joint_states`
  (`right_joint1..7`, match by name). Start: Franka Desk (Chrome, `172.16.0.4` or `.6`) unlock brakes + activate
  FCI; on the NUC `cd multipanda_ros2 && ./run`, `source install/setup.bash`, `ros2 launch franka_bringup
  multimode_franka.launch.py robot_ip_1:=172.16.0.<4|6>`. Lab notes: Notion page "NUC and Franka controller".
- **Domains**: the `real` tasks set 7. Never run anything on domain 7 without the user knowing the robot is live;
  use another domain (e.g. 42) for tests.
- **Fast DDS profile** (`config/fastdds.xml`, loaded via `[activation.env]`): 16 MB shared-memory segment (the
  default 512 KB dropped camera frames to ~5 Hz) + UDP restricted to `${ROBOT_NET_IP}` and loopback.
  `config/station_env.sh` sets `ROBOT_NET_IP` to this machine's `172.16.0.x` address (`ROBOT_NET_PREFIX` overrides
  the subnet; fallback 127.0.0.1). Without the restriction the Wi-Fi/docker interfaces were advertised too and no
  pose data arrived. Fast DDS (Jazzy) ↔ CycloneDDS (Humble) works once that's set; type hash `INVALID` is normal.

## Hardware notes

- **Cameras: OAK-D Pro** (`contract.CAMERAS` = `oak`, `oak_1`; `cameras.use: [oak_1]` = only oak_1 runs, label
  "Side"). Colour: the full sensor 2x2-binned (1352x1012, 4:3, ~63 x 50 deg) resized to 960x720 (width a multiple
  of 16, or depth alignment kills the stream), fixed focus (`cameras.lens` in `station.yaml`; refocusing needs
  `calib-cams` and `calib-handeye`, which were on the deleted `debug` branch). Depth 640x400 stereo aligned
  to colour on the camera, IR projector 800 mA. Units pinned in `cameras.mxid` (`oak` = `1844301041F9AC0F00` since 2026-12-11, not yet calibrated: `cam_world_calib.json` `oak` is the old unit `18443010011AAA0F00`;
  `oak_1` = `19443010914B9A2E00`). Only one process can open an OAK; needs USB 3. In depthai 2.32 `dai.Device` needs
  a `DeviceInfo` from `getAllAvailableDevices()`. Calibration: `config/cam_world_calib.json` and
  `config/world_base_calib.json` (recopy after recalibrating).
- **ORCA hand**: `/dev/ttyACM0`/`ACM1` (`port: auto`), `root:dialout` (the station account is in `dialout`; a new
  group needs all sessions to end, or a reboot; meanwhile `sg dialout -c "<cmd>"`). `config/orca/calibration.yaml`
  is gitignored; back it up outside git (`~/orca_calibration_backups/`). hand_node refuses to start without it unless
  `calibrate:=true`. Wrist neutral −37 deg (= `policy.retarget.wrist_deg`). Motor 12 intermittently misses sync reads
  at rest. Once every motor stopped answering after moving to neutral and the ttyACM devices re-enumerated
  (suspected brown-out; `sudo dmesg -w` would show it). The serial bus handles ~140–160 sync reads/s; hand_node reads
  at 100 Hz.
- **Hand mount (2026-12-09)**: 90° L bracket `Franka_90deg_ORCAv2_revU` (`assets/robot/bracket.stl`, from
  `RWR_Task2_Mount.3mf`): its leg's outer face on the flange (rotated 270°), the 8 mm adapter
  (`assets/robot/adapter.stl`, from `FrankaConnector.step`, centred on the bracket's boss) on the base plate's inner
  face, the ORCA on the adapter with its wrist axis parallel to the bracket walls. `arm.T_flange_mount` and
  `arm.parts` (drawn in the Robot 3D view) in `station.yaml`; rotations were picked by projecting the bracket mesh
  and finger tips on an oak_1 frame.
- **ORCA wrist calibration**: orca_core maps the calibrated motor stops linearly onto `config/orca/config.yaml`
  `joint_roms.wrist`; the wrist calibration can stop short (blocked, or under load), and orca_core skips the wrist
  on recalibration unless `calibrate(force_wrist=True)`. The wrist motor's position reference shifts between
  power-ups/swaps: recalibrate after replugging. Check against the camera with a torque-off sweep (fit true vs
  reading). The current hand: true stops −56.5…+37 (= its `joint_roms.wrist`), held fixed at −37 (measured −35 at home).
- **Franka**: pose at ~30 Hz. `arm.home` = `[0.3059, -0.0295, 0.3102, 0.8587, -0.0068, -0.5125, -0.0016]` (flange
  pose re-read 2026-12-10 with the L bracket, wrist at −37; earlier homes are commented in `station.yaml`; the Desk
  end-effector transform must stay cleared). `arm.workspace` x from 0.07 to include it.
  The NUC runs the MPC controller; a Reflex (`power_limit_violation`) can stop the arm while the pose still streams:
  check `robot_mode` first when the arm won't move.

## Testing without disturbing a running station

- Anything beyond imports touches real hardware. The user often runs a station on port 8000: to try the server
  alone use `IMITATE_DEPLOY_CONFIG=<copy of station.yaml with station.port 8001>` and `ROS_DOMAIN_ID=42`. A
  policy_node dry run works on domain 42 with fake publishers for `/right/hand/joint_states`,
  `/right/arm/end_effector_pose` (frame world) and `/tracker/object_points` (preview publishes actions/metrics/debug
  and nothing on the command topics). A test subscriber on the arm command topic counts as an arm controller unless
  its node is named `station`.
- Never kill processes you didn't start; check with `ps` afterwards that nothing you started is left. Start test
  processes in their own process group (`setsid bash -c 'echo $$ > pgid; exec <cmd>' &`) and stop them with
  `kill -INT -- -<pgid>` (signalling only `pixi` leaves ros2 launch children holding port 8000).
- `pkill -f`/`pgrep -f` patterns also match your own shell's command line; anchor them to the interpreter path.
- `ros2` puts its env's `bin/` first on `sys.path`; an env with PySide6 has an unrelated `bin/deploy.py` that
  shadows our package (hence the `sys.path.insert` in `robot.launch.py`).
- `ros2 topic pub/echo` under pixi take several seconds to start; `ros2 topic echo` truncates strings unless
  `--full-length`.
- Dashboard UI checks: headless Chrome via CDP (`google-chrome --headless=new --remote-debugging-port=...`, driven
  from the pixi Python's `websockets`), screenshots + `Runtime.evaluate`; override `window.confirm` for Start.

## Open items / ideas (not implemented)

- Not yet run on the robot after the 2026-12-09 port from `debug`: Preview with the real camera + tracker, Home,
  then Start.
- **Torque handling (from rwr_system)**: any position command re-enables torque on these Feetech motors; rwr's hand
  node drops commands while torque is off and sets the goal to the current pose before re-enabling. Ours does
  neither.
- hand_node should detect a lost hand connection (all motors unavailable) and report it clearly.
- A fingertip floor check in policy_node (the workspace only clips the flange; the fingers reach ~18 cm past it).
- The demos' implied flange poses are mostly behind `arm.workspace` / unreachable for the Panda (offline check of
  all 54 episodes): expect the arm to be clipped.
- Dashboard ideas: start/stop the Franka controller over SSH, a robot setup checklist panel, "Recover arm" button,
  start-on-boot. Keep unlocking brakes a deliberate human action. The Hand card has no meshes (lines only).
