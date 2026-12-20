# Robot side: ROS 2 nodes, policy runner, dashboard

[pixi](https://pixi.sh) environment with ROS 2 Jazzy from RoboStack (`linux-64`; the station runs on the Ubuntu
laptop with the NVIDIA GPU).

```bash
curl -fsSL https://pixi.sh/install.sh | bash      # once
cd packages/deploy
pixi install -e station                           # after a pixi.toml change only; otherwise use --as-is below
pixi run --as-is -e station real-vision           # hand + camera + tracker + policy node + dashboard
                                                  # at http://127.0.0.1:8000 (start the Franka controller first)
pixi run --as-is -e hw real                       # the same without the tracker (no torch)
```

Launch options: `station:=false`, `policy:=false`, `calibrate:=true` (the hand sweeps its full range),
`tracker:=true|false` (default `vision.enabled`).

## What runs

| Node | What | Topics |
|---|---|---|
| `hand_node` | ORCA v2 via orca_core | in `/right/hand/command`, out `/right/hand/joint_states` (100 Hz), services `/right/hand/estop`, `/right/hand/set_torque` |
| `oak_node` | the OAK-D Pro cameras in `cameras.use` (depthai 2.x) | per camera `/<cam>/color/image_raw` (960x720 rgb8, full 4:3 field of view), `/<cam>/depth/image_raw` (mm, aligned to colour), `/<cam>/color/camera_info` |
| `tracker_node` | object points: Grounding DINO + SAM 2 once, then CoTracker3 online, lifted with depth (station env, GPU) | out `/tracker/object_points` (PointCloud2, robot frame), `/tracker/state`, `/tracker/metrics`; in `/tracker/command` |
| arm | external Franka controller (NUC) | in `/right/arm/end_effector_pose_cmd`, out `/right/arm/end_effector_pose` (frame `world`) |
| `policy_node` | the plugin from `station.yaml` | see below |
| station | `deploy.station.server` | dashboard + API, port 8000 |

Topic names are in `packages/kinematics/contract.py`; rates, limits, calibration files and paths in
`config/station.yaml`.

## Dashboard

http://127.0.0.1:8000 while the station runs: a static page in `packages/dashboard/web/` (plain HTML/JS, no build
step, works offline) served by `deploy.station.server`. It shows the camera(s), topic health against
`station.expected_hz`, the arm and hand (measured, commanded, policy target), policy and tracker metrics, the event
log, and the policy/tracker/hand buttons. **Esc** or E-STOP stops the policy and releases the hand. There is no
login: keep `station.host: 127.0.0.1`.

## Running the policy

Commands on `/policy/command` (the dashboard buttons send them):

- **preview**: runs the policy on the measured state; its targets go to `/policy/action_*` (green in the
  dashboard) and `/policy/debug`, nothing goes to the robot. Needs no arm controller.
- **start**: runs the policy and sends every action to `/right/hand/command` and
  `/right/arm/end_effector_pose_cmd`: **the robot moves.** Stop a preview first.
- **home**: hand to neutral, arm to `arm.home`. **stop** / **reset**: back to idle (reset also clears the step
  count).

Every action is clamped to the hand's ranges of motion and the arm target clipped to `arm.workspace`; there is no
speed or step limit. Start/home refuse without an arm controller subscribed to the arm command topic, or when the
arm pose isn't in frame `world`. A stale hand, arm or object-point observation, or an exception in the policy, stops
the run with status `fault`.

The trained policy is `deploy.policies.point_track:PointTrackPolicy` (model: `policy.model.module`, the VN
transformer or AINA's network; checkpoint: `policy.checkpoint`, in the gitignored `checkpoints/`):

1. `pixi run --as-is -e station real-vision`, with the objects in view and the hand clear.
2. **Track objects** (Objects row shows the points), then **Preview** and watch the green targets.
3. **Stop**, then **Start** with a hand on the Franka's physical E-stop.

The dashboard E-stop goes through software and the network: keep the Franka's E-stop and the hand's power within
reach.

## Networking

The Franka controller is multipanda_ros2 in Docker on the NUC (172.16.0.254): ROS 2 Humble, CycloneDDS,
`ROS_DOMAIN_ID=7`. The `real` tasks set that domain. `config/station_env.sh` restricts Fast DDS to this machine's
172.16.0.x address (`ROBOT_NET_PREFIX` to change it) and `config/fastdds.xml` enlarges its shared-memory segment
(the default one dropped camera frames to ~5 Hz).
