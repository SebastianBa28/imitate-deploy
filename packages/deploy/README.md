# Robot side: ROS 2 nodes, tracker, policy runner, station GUI

How the pick and place itself works, and how to run a trial: the [top-level README](../../README.md). This page is
the reference for what runs on the station.

[pixi](https://pixi.sh) environment with ROS 2 Jazzy from RoboStack (`linux-64`). It runs on the Ubuntu station
laptop with the NVIDIA GPU; the Franka controller runs on the NUC.

```bash
cd packages/deploy
pixi install -e pose                       # after a pixi.toml change only; otherwise always --as-is below
IMITATE_DEPLOY_CONFIG=config/station_scripted.yaml pixi run --as-is -e pose real-fp   # the whole station
pixi run --as-is -e hw real                # hand + cameras + policy node + GUI, no tracker (no torch)
pixi run --as-is -e hw real calibrate:=true   # recalibrate the ORCA hand (the fingers sweep their range)
```

- Environments:
  - `hw`: hand and cameras;
  - `station`: + torch, for the CoTracker tracker;
  - `pose`: + FoundationPose, needed by the pick and place.
- Launch options (`launch/robot.launch.py`): `station:=false` (no GUI), `policy:=false`, `tracker:=true|false`,
  `calibrate:=true`, `bag:=true` (record every topic with `ros2 bag`).
- **Configuration:** everything comes from `config/station.yaml`: cameras, rates, limits, workspace, home pose,
  calibration files, tracker, policy. `IMITATE_DEPLOY_CONFIG` swaps in another file. A file can start with
  `extends: station.yaml` and hold only what differs, like the `station_scripted*.yaml` task configs. Topic names
  are in `packages/kinematics/contract.py`.
- **If `pixi install -e pose` fails building `imitate-deploy`** (`ModuleNotFoundError` from `kernels`): run
  `uv pip uninstall --python .pixi/envs/pose/bin/python kernels`, then install again.
- **After a torch upgrade** FoundationPose's extensions break (`undefined symbol`): rebuild them with
  `FORCE=1 pixi run -e pose build-fp`.

## What runs

| Process | What | Topics |
|---|---|---|
| `hand_node` | ORCA v2 via orca_core (`config/orca/config.yaml`, calibration `config/orca/calibration.yaml`) | in `/right/hand/command`, out `/right/hand/joint_states` (100 Hz), services `/right/hand/estop`, `/right/hand/set_torque` |
| `oak_node` | the OAK-D Pro cameras in `cameras.use` (depthai 2.x) | per camera `/<cam>/color/image_raw` (960x720), `/<cam>/depth/image_raw` (mm, aligned to colour), `/<cam>/color/camera_info` |
| `fp_tracker_node` | FoundationPose (`vision.backend: foundationpose`): Grounding DINO + SAM 2 masks, mesh registration, then tracking in each camera of `vision.cameras`; publishes each object's fixed surface slots moved by its pose | out `/tracker/object_points` (robot base frame), `/tracker/state`, `/tracker/metrics`; in `/tracker/command` |
| arm | the Franka controller on the NUC | in `/right/arm/end_effector_pose_cmd`, out `/right/arm/end_effector_pose` (frame `world`) |
| `policy_node` | the policy in `policy.plugin` (`ScriptedPickPolicy` for the pick and place) | see below |
| station GUI | `python -m deploy.station.app` (PySide6) | reads everything; sends the buttons' commands |

The CoTracker tracker (`tracker_node`, `vision.backend: cotracker`, `station` env) and the learned policy
(`deploy/policies/point_track.py`) stay in the code, but the pick and place uses neither.

## Station GUI

The GUI opens with the launch; closing it leaves the nodes running.

- **Policy card:** Track objects, Preview, Start, Stop, Home, Reset, and the **Task** dropdown (`station.profiles`:
  switches the policy and tracker to another task's config while idle).
- **Cameras:** with overlays for the tracked objects, the robot keypoints and the policy's plan.
- **Arm and hand:** 3D models, measured and commanded.
- **Topic health** (rates against `station.expected_hz`) and **Live values** (tracker fits, wrist error).
- **Esc** or **E-STOP** stops the policy and releases the hand. That goes through software and the network: keep the
  Franka's physical E-stop and the hand's power within reach.

## Policy commands

Commands on `/policy/command` (the GUI buttons send them):

- **start:** runs the policy; its actions go to `/right/hand/command` and `/right/arm/end_effector_pose_cmd`.
  **The robot moves.** The pick and place ends the run itself (`finished`) and the node goes back to idle.
- **preview:** runs the policy on the measured state; targets go only to `/policy/action_*` and `/policy/debug`.
- **home:** the hand to neutral, the arm to `arm.home`, the common start pose.
- **stop** / **reset:** back to idle.

Every hand action is clamped to the joints' ranges of motion, and every arm target is clipped to `arm.workspace`.
Start and home refuse without an arm controller listening, or when the arm's pose isn't in frame `world`. A stale
observation or an exception in the policy stops the run with status `fault`. The node publishes `/policy/state`,
`/policy/metrics` and `/policy/debug` (the plan, phase and corrections each tick).

## Tools (`tools/`)

| Tool | What |
|---|---|
| `extract_skill.py` | demonstration → skill file |
| `trials.py` | nominal waypoints for the baseline, run labels, results table |
| `trace_run.py` | one run traced back to the demonstration |
| `scripted_dryrun.py`, `pour_reach.py` | the policy offline against a fake arm, hand and tracker |
| `capture_grasp.py` | camera frames + robot state during the descent and the close (read-only) |
| `record_hand_posture.py` | reads a hand posture shaped by hand, torque off (for `scripted_grasp*.yaml`) |
| `record_run.py` | records commands vs measured state of a run (read-only) |
| `sample_mesh_points.py`, `make_box_meshes.py` | object meshes and their tracking slots |
| `build_foundationpose.sh` | builds FoundationPose's CUDA extensions (`pixi run -e pose build-fp`) |
| `fake_station.py`, `gui_check.py` | the GUI and policy node without hardware (refuse ROS domains 0 and 7) |

## Networking

- **The Franka controller** is multipanda_ros2 in Docker on the NUC (172.16.0.254): ROS 2 Humble, CycloneDDS,
  `ROS_DOMAIN_ID=7`.
  - Start it: in Franka Desk (`172.16.0.4` or `.6`), unlock the brakes and activate FCI. Then on the NUC:
    `cd multipanda_ros2 && ./run`, `source install/setup.bash`, then
    `ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:=172.16.0.<4|6>`.
  - The Desk end-effector transform must stay cleared.
- **The `real*` tasks** set domain 7. Use another domain (e.g. 42) for anything that must not reach the robot.
- **Fast DDS:** `config/station_env.sh` restricts it to this machine's `172.16.0.x` address (`ROBOT_NET_PREFIX` to
  change the subnet). Without that no pose data arrives. `config/fastdds.xml` enlarges its shared-memory segment
  (the default dropped camera frames to ~5 Hz).
- **Arm check:** `ROS_DOMAIN_ID=7 pixi run --as-is -e hw ros2 topic echo --once /right/arm/end_effector_pose`.

## Hardware notes

- **OAK-D Pro:** units pinned by serial in `cameras.mxid`. They need USB 3, and only one process can open each.
  Colour is the full 4:3 sensor at a fixed focus (`cameras.lens`); refocusing means calibrating again.
- **ORCA hand:** `/dev/ttyACM*`, and the user must be in `dialout`. `hand_node` refuses to start without
  `config/orca/calibration.yaml` unless `calibrate:=true`. The wrist is held at −37°. Recalibrate after replugging
  the wrist motor.
- **Hand mount:** a 90° L bracket and an 8 mm adapter (`assets/robot/bracket.stl`, `adapter.stl`). The transform is
  `arm.T_flange_mount` in `station.yaml`.
- **The arm:** it reports its pose at ~30 Hz. A reflex (`power_limit_violation`) can stop it while the pose still
  streams: check the GUI's arm light first when it won't move.
