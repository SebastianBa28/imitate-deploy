# imitate-deploy: pick and place from one Aria demonstration

A Franka Panda with an ORCA v2 right hand puts a Rubik's cube into a cardboard tray, wherever the two stand on the
table. The motion comes from one human demonstration recorded with Meta Project Aria Gen 2 glasses. This repo
holds the method, the fixed-waypoint baseline it is compared against, the trial tools, and the tools that trace a
robot run back to the demonstration. The evaluated version is tagged `scripted-final`.

```
Aria recording ──(imitate-data: hand tracking + FoundationPose object poses)──> LeRobot dataset
   dataset ──tools/extract_skill.py──> config/skill_aria.yaml                       (once, offline)
   OAK-D camera ──FoundationPose tracker──> cube + tray poses
   skill + poses ──ScriptedPickPolicy──> waypoints ──> Franka (controller on the NUC) + ORCA hand
```

- [The method](#the-method): what comes from the demonstration and what the robot decides itself
- [Setup](#setup): environment, models, calibration
- [Running a trial](#running-a-trial): start, reset, label, results table
- [From demonstration to robot motion](#from-demonstration-to-robot-motion): the skill file and the trace tool
- [Files](#files) and [external code](#external-code-models-and-data)

Robot-side reference (nodes, topics, GUI, networking): [packages/deploy/README.md](packages/deploy/README.md).

## The method

The approach follows the task's recommended starting point: keyframes from the demonstration, hand poses relative to
the object and the tray, and a fixed ORCA grasp preset. No learned model is involved.

### What comes from the demonstration

`tools/extract_skill.py` reads one demo from the dataset (per frame: the right hand's keypoints from the Aria hand
tracking, the cube and tray poses from FoundationPose, a grasp flag) and finds five keyframes:

1. `grasp`: the fingers start to close;
2. `approach`: the last frame before it with the palm 8 cm away;
3. `lift`: the first frame after the grasp with the palm 8 cm away again;
4. `place`: the last frame before the fingers open;
5. `release`: the first frame after it with the palm 8 cm away.

From them it keeps only numbers that are relative to the cube, the tray or the hand. So neither the glasses nor the
demo's table need to line up with the robot:

| Quantity | Meaning | Relative to |
|---|---|---|
| `grasp.pitch_deg`, `roll_deg` | how the palm is tilted at the grasp | gravity |
| `grasp.yaw_to_face_deg` | where the fingers point, from the nearest cube face | the cube |
| `grasp.approach_dir` | the direction the palm comes from before the grasp | the hand's heading |
| `lift.height_m` | how high the cube is carried | where it stood |
| `place.cube_in_tray_m` | where the cube is released | the tray |

The cube skill, [`config/skill_aria.yaml`](packages/deploy/config/skill_aria.yaml), comes from episode 79
(`lower_table_dec10_84`) of [`RWR-Imitate/rubiks-foundationpose`](https://huggingface.co/datasets/RWR-Imitate/rubiks-foundationpose)
at revision `5780da4`. Running the command again reproduces it exactly:

```bash
cd packages/deploy
uvx --from huggingface_hub hf download RWR-Imitate/rubiks-foundationpose --repo-type dataset --revision 5780da4 --local-dir ../../datasets/rubiks-foundationpose
uv run --no-config --with 'numpy<2.3' --with pyarrow --with pyyaml --with scipy python -I tools/extract_skill.py \
    ../../datasets/rubiks-foundationpose --episode 79 --hub RWR-Imitate/rubiks-foundationpose@5780da4
```

Without `--episode` it ranks every clean demo in the dataset and takes the most typical one; `--frames` sets the
keyframes by hand.

### What the robot decides itself

- **The fingers:** the ORCA uses its own open and grasp postures and its own grasp point,
  [`config/scripted_grasp.yaml`](packages/deploy/config/scripted_grasp.yaml). The fingers are not retargeted from
  the human.
- **Speeds, clearances, tolerances, timeouts:** `policy.scripted` in
  [`config/station_scripted.yaml`](packages/deploy/config/station_scripted.yaml).
- **Fitting the demo to the robot's reach.** Each run logs what it changed (`plan`):
  - the fingers point along the cube face closest to the preferred direction;
  - the palm's tilt is reduced step by step if the fingers would hit the table or the tray;
  - the approach is made at least 60° steep;
  - every waypoint must lie inside `arm.workspace`.

### Perception

The FoundationPose tracker (`deploy/vision/fp_tracker.py`) segments the cube and the tray once (Grounding DINO + SAM
2), registers each object's mesh (`config/meshes/`), then tracks it in the OAK-D camera(s) listed in
`vision.cameras`. The policy reads the poses only at three moments:

- before the arm moves (`locate`: averaged over 1 s, refused if they move or don't make sense);
- after the lift, to check the grasp;
- at the end, to check the tray.

### Execution

The policy is [`deploy/policies/scripted_pick.py`](packages/deploy/deploy/policies/scripted_pick.py)
(`ScriptedPickPolicy`). Its phases:

1. `detect` and `locate`: find the objects, plan;
2. `above` and `aim`: to 4.5 cm before the grasp, along the demonstrated approach;
3. `descend` and `close`: onto the cube, fingers closed;
4. `lift` and `check`: up to the demonstrated height; did the cube come along?
5. `transport`, `place` and `release`: over the demonstrated place in the tray, down, open;
6. `retreat` and `verify`.

Every arm move is a straight line with a minimum-jerk profile, confirmed by the measured pose; the run stops with a
fault rather than carry on from the wrong place.

- **Aim correction.** The arm settles 6–13 mm / 3–10° off its command, which is 3–4 cm at the grasp point. The
  precise moves measure the error at the grasp point and push the command past the target until it is within 5 mm.
- **Retry.** If the tracked cube did not rise with the hand, the hand reopens in place and the policy plans again,
  while enough of the 90 s limit is left.

### The baseline

[`config/station_fixed.yaml`](packages/deploy/config/station_fixed.yaml) (`method: fixed`) replays the flange
waypoints of one successful run at the nominal layout, from
[`config/fixed_waypoints.yaml`](packages/deploy/config/fixed_waypoints.yaml) (written by `tools/trials.py nominal`).
It uses the same phases, grasp, speeds, controller and start pose, but never looks at the scene: no grasp check, no
retry.

## Setup

The station is an Ubuntu 24.04 laptop with an NVIDIA GPU (RTX 5060, CUDA 12.8), one or two Luxonis OAK-D Pro cameras
and the ORCA hand on USB. The Franka controller runs on a separate NUC.

1. **pixi** (ROS 2 Jazzy from RoboStack and every Python dependency, pinned in `pixi.lock`):
   ```bash
   curl -fsSL https://pixi.sh/install.sh | bash
   cd packages/deploy
   pixi install -e pose
   pixi run --as-is -e pose build-msgs        # franka_msgs, for the arm's state
   ```
2. **FoundationPose:** clone it next to `packages/`, put its weights in `third_party/FoundationPose/weights/` (the
   two folders from its README's Google Drive link), then build its CUDA extensions into the env (pytorch3d takes
   10–20 min):
   ```bash
   git clone https://github.com/NVlabs/FoundationPose third_party/FoundationPose
   cd packages/deploy && pixi run -e pose build-fp
   ```
   Grounding DINO and SAM 2.1 download from Hugging Face on first use.
3. **Calibration:** in `packages/deploy/config/`.
   - Cameras and table: `cam_world_calib.json` (camera ↔ table, ChArUco board) and `world_base_calib.json` (table ↔
     robot base, hand-eye): the `cams_dec11` calibration, made with `packages/calibrate` on this repo's
     `foundationpose` branch; a copy with its session notes is in
     [imitate-data](https://github.com/SebastianBa28/imitate-data) `raw_data/calib/cams_dec11/`.
   - Table height: `policy.scripted.table_z_m` in `station_scripted.yaml`.
   - ORCA hand: `config/orca/calibration.yaml`. orca_core writes it and it belongs to one physical hand, so it is
     not in git. Make it with `pixi run --as-is -e hw real calibrate:=true` (the fingers sweep their range).
   - Camera units are pinned by serial in `station.yaml` (`cameras.mxid`).
4. **The Franka controller** (multipanda_ros2 in Docker on the NUC, ROS 2 Humble, `ROS_DOMAIN_ID=7`):
   - in Franka Desk, unlock the brakes and activate FCI; the Desk end-effector transform must stay cleared;
   - on the NUC, start `franka_bringup multimode_franka.launch.py`.

   Networking details: [packages/deploy/README.md](packages/deploy/README.md#networking).

## Running a trial

All commands run from `packages/deploy`.

**Start the station (one command):**

```bash
IMITATE_DEPLOY_CONFIG=config/station_scripted.yaml pixi run --as-is -e pose real-fp   # the Aria method
IMITATE_DEPLOY_CONFIG=config/station_fixed.yaml    pixi run --as-is -e pose real-fp   # the baseline
```

This starts the hand, the camera(s), the tracker, the policy node and the station GUI. Keep a hand on the Franka's
physical E-stop; **Esc** or the GUI's E-STOP stops the policy and releases the hand.

**Each trial:**

1. **Reset:** take the cube out of the tray, set the cube and tray at the layout, hands out of the workspace.
2. **Home** in the GUI: the arm to the common start pose, the hand to neutral. Start refuses unless the arm is there.
3. **Start.** The robot finds the objects, plans and runs the whole pick and place, then waits 1 s and checks the
   tray. When it reports done, the policy is idle again.
4. **Label it**, failed runs too:
   ```bash
   pixi run --as-is -e pose python tools/trials.py label --layout 3 --success
   pixi run --as-is -e pose python tools/trials.py label --layout 3 --fail "slipped out while lifting" [--intervention]
   ```

**Results:** every run appends a line to `.cache/scripted_runs.jsonl` (method, outcome, duration, retries, poses,
plan, corrections). `tools/trials.py label` adds the judgement to `results/trials.csv`. The table:

```bash
pixi run --as-is -e pose python tools/trials.py table   # Markdown, counts per method, 90 s limit applied
```

**The baseline's nominal waypoints:** after a successful Aria run at the nominal layout, run
`tools/trials.py nominal` (or `nominal --last` for the last run, judged a success by eye).

**Offline check (no robot, ROS or GPU):** `pixi run --as-is -e pose python tools/scripted_dryrun.py` runs the policy
against a fake arm (which lags and settles off its command like the real one), a fake hand and a fake tracker. It
covers the lab demos' layouts, layouts moved 5–10 cm (both methods), rotated layouts and failure cases. It checks
logic, geometry and reach, not whether the real fingers hold the cube.

The offline tools (`trials.py`, `trace_run.py`, `scripted_dryrun.py`, `extract_skill.py`) also run without the pixi
env: `uv run --no-config --with 'numpy<2.3' --with pyyaml --with scipy --with pyarrow python -I tools/<tool>.py`.

## From demonstration to robot motion

The skill file keeps, besides the numbers above, the human palm's pose at each keyframe relative to the cube or the
tray. `tools/trace_run.py` takes one logged run and writes the whole chain as Markdown:

1. the demo's keyframes;
2. the skill's numbers;
3. this run's layout;
4. the human palm keyframes placed on this layout;
5. the robot's plan next to them (finger heading, approach direction, lift height, release point) and its flange
   waypoints;
6. what the arm did (corrections, outcome).

```bash
pixi run --as-is -e pose python tools/trace_run.py                                  # the last finished Aria run
pixi run --as-is -e pose python tools/trace_run.py --run 12 --out results/trace_example.md
```

## Other objects

Each task is one config extending `station_scripted.yaml`, with its own prompts, meshes, skill, grasp and run log.
The GUI's **Task** dropdown switches between them while idle (then click Track objects).

| Task | Config | Skill from |
|---|---|---|
| Cube → cardboard tray (the evaluated task) | `station_scripted.yaml` | `rubiks-foundationpose` episode 79 |
| Tin can → metal bowl | `station_scripted_tin.yaml` | [`RWR-Imitate/imitate-demo`](https://huggingface.co/datasets/RWR-Imitate/imitate-demo) episode 2 |
| Tin can → cardboard tray | `station_scripted_tin_tray.yaml` | the tin's grasp + the cube's place |
| Cube → metal bowl | `station_scripted_cube_bowl.yaml` | the cube's grasp + the tin's place |
| Red Bull can → pour into the bowl | `station_scripted_pour.yaml` | `imitate-demo` episode 5 (`extract_skill.py --pour`) |

## Files

All paths below are in `packages/deploy/`.

| File | What |
|---|---|
| `deploy/policies/scripted_pick.py` | the policy: phases, planning, aim correction, retry, run log |
| `deploy/policies/pour.py` | the pour task's planner |
| `tools/extract_skill.py` | demonstration → skill file |
| `config/skill_aria*.yaml`, `skill_pour.yaml` | the extracted skills |
| `config/scripted_grasp*.yaml` | the ORCA's grasp postures and grasp point per object |
| `config/station_scripted*.yaml`, `station_fixed.yaml` | task configs (Aria method, baseline) |
| `config/fixed_waypoints.yaml` | the baseline's nominal waypoints |
| `config/meshes/` | object meshes + their tracking slots |
| `config/cam_world_calib.json`, `world_base_calib.json` | camera and robot calibration |
| `tools/trials.py` | nominal waypoints, labels, results table |
| `tools/trace_run.py` | one run traced back to the demonstration |
| `tools/scripted_dryrun.py`, `scripted_layouts.json` | offline check |
| `tools/capture_grasp.py`, `record_hand_posture.py`, `record_run.py` | on-robot debugging |
| `deploy/nodes/`, `deploy/vision/`, `deploy/station/` | ROS nodes, tracker, GUI |
| `../kinematics/` | robot kinematics (ORCA and Panda FK, hand IK, hand keypoints, topic names) |

Other branches hold the learned policy (`control-fp`, `oscar_vlm`, with the VLM coach) and simulation work (`sim2real`,
`data-correction`).

## External code, models and data

| What | Used for |
|---|---|
| [FoundationPose](https://github.com/NVlabs/FoundationPose) (NVIDIA, non-commercial licence), with nvdiffrast and pytorch3d | object pose tracking |
| [Grounding DINO](https://huggingface.co/IDEA-Research/grounding-dino-base), [SAM 2.1](https://huggingface.co/facebook/sam2.1-hiera-large) (via transformers) | finding and segmenting the objects |
| orca_core | ORCA hand driver |
| multipanda_ros2 (on the NUC) | Franka controller |
| ROS 2 Jazzy (RoboStack), depthai, PySide6, pyqtgraph | middleware, cameras, GUI |
| Project Aria tools, Aria Gen 2 hand tracking and VIO | the demonstration (processed in [imitate-data](https://github.com/SebastianBa28/imitate-data)) |
| rwr_system (ETH RWR course code) | starting point for driving the hand and the arm |

Written by the group: everything in `packages/deploy/deploy/`, `packages/deploy/tools/` and `packages/kinematics/`
(the skill extraction, the policy and its planning, aim correction and retry, the tracker node, the station GUI, the
kinematics and hand IK, the trial and trace tools), the configs and meshes, and the data processing in imitate-data.
