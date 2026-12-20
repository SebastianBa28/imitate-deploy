# Deployment handout: running the robot station from another account

For a Claude Code session, or a person, taking over the robot station on this laptop (Ubuntu 24.04, RTX 5060)
from a **different user account**. Read it top to bottom once. `CLAUDE.md` in the repo root has the full technical
detail; this file is the operational path. State as of **2026-12-09**.

The system: an imitation-learning policy (trained on Aria-glasses human demos) drives an **ORCA v2 right hand** on a
**Franka Panda**. Inputs are the hand/arm state and the 3D points of the tracked objects (cube + tray, seen by an
**OAK-D Pro** camera). Everything runs as ROS 2 Jazzy nodes in a pixi environment, with a native Qt GUI (the
"station").

---

## 0. Safety rules (read before anything moves)

- **ROS domain 7 is the live robot.** The Franka controller on the NUC listens on `ROS_DOMAIN_ID=7`. Anything you
  publish there can move the arm. Use another domain (42–46) for tests, and never run anything on 7 without the
  operator knowing the robot is live.
- **No speed or step limits.** Policy targets go to the arm and hand as they are, clamped only to the hand's ranges
  and to the arm workspace box. The box clips only the **flange**; the L bracket hangs about 20 cm below it and can
  reach the table. Keep a hand on the **physical Franka E-stop** whenever the policy can command (Start, Home).
- In the GUI, **Esc** or the red **E-STOP** button = policy stop + hand E-stop. The hand E-stop disconnects the hand
  until `hand_node` restarts.
- **`policy_node` is the only node that commands the robot.** Don't publish on `/right/arm/end_effector_pose_cmd`
  or `/right/hand/command` yourself.
- **Never kill processes you didn't start.** Several accounts share this machine. Check with `ps` before and after.
- Unlocking the Franka brakes is a deliberate human action in Franka Desk; don't automate it.

---

## 1. One-time setup for a new account

### 1.1 Access and groups
- The account must be in **`dialout`** to open the hand (`/dev/ttyACM0/1`, `root:dialout`). `rwr_ta`, `skin` and
  `rwrumi` already are; check with `id`. A newly added group only applies after **all** of that account's
  sessions end (a reboot is surest).
- The repo is private on GitHub: `https://github.com/SebastianBa28/imitate_aria` (branch **`control`**). The
  account needs GitHub access, through an SSH key or an HTTPS token.
- The robot network is wired, **172.16.0.x** (NUC `172.16.0.254`, Franka `172.16.0.4` or `.6`). The laptop must
  have a 172.16.0.x address on that interface (`ip -4 addr`).

### 1.2 Clone and install
```bash
curl -fsSL https://pixi.sh/install.sh | bash        # pixi (once per account), then reopen the shell
git clone https://github.com/SebastianBa28/imitate_aria.git ~/imitate_aria
cd ~/imitate_aria && git checkout control
cd packages/deploy
pixi install -e station                              # ROS 2 Jazzy + CUDA 12.8 torch + GUI; several GB, takes a while
pixi run --as-is -e station build-msgs               # franka_msgs (the arm's robot mode for the GUI)
```
- If `pixi install -e station` fails building `imitate-deploy` with `ModuleNotFoundError: filelock` / `httpcore2`
  (from `kernels`): run `uv pip uninstall --python .pixi/envs/station/bin/python kernels`, then
  `pixi install -e station` again.
- **Always run with `pixi run --as-is -e station …`** afterwards. Without `--as-is`, pixi re-validates the env on
  every call and can stall.

### 1.3 Files that are NOT in git (copy them from the account `imitate`)
`/home/imitate` is not readable by other accounts, so the operator (or `sudo`) has to copy these over, for
example through a shared folder or the USB stick:

| What | From (account `imitate`) | To (new account) | Needed for |
|---|---|---|---|
| ORCA calibration of the hand that's mounted | `~/imitate_aria/packages/deploy/config/orca/calibration.yaml` | same path in the new clone | `hand_node` refuses to start without it |
| Policy checkpoints | `~/imitate_aria/packages/deploy/checkpoints/*.pt` | `packages/deploy/checkpoints/` | `policy_node` (see `policy.checkpoint`) |
| CoTracker code + weights | `~/.cache/torch/hub/` (`facebookresearch_co-tracker_main/`, `checkpoints/scaled_online.pth`) | `~/.cache/torch/hub/` | `tracker_node` (`vision.tracker.hub_dir`) |
| Calibration backups (optional) | `~/orca_calibration_backups/` | anywhere | going back to an earlier hand calibration |

Grounding DINO (`IDEA-Research/grounding-dino-base`) and SAM 2 (`facebook/sam2.1-hiera-large`) download into
`~/.cache/huggingface` on the first "Track objects" (needs internet once).

The hand calibration belongs to **one physical hand and one power-up**. The wrist motor's position reference shifts
when the hand is replugged or swapped. After that, recalibrate (section 4.4); don't trust an old file.

---

## 2. Starting the arm (Franka + controller on the NUC)

1. **Franka Desk** (Chrome, `https://172.16.0.4` or `.6`): unlock the brakes, activate **FCI**.
2. **NUC** (`172.16.0.254`): the controller is multipanda_ros2 in Docker (`multipanda-container`, ROS 2 Humble,
   CycloneDDS, domain 7):
   ```bash
   cd multipanda_ros2 && ./run
   source install/setup.bash
   ros2 launch franka_bringup multimode_franka.launch.py robot_ip_1:=172.16.0.4    # or .6
   ```
   The NUC is shared: check `docker ps` before starting anything. Lab notes: Notion page "NUC and Franka controller".
3. **Link check from the laptop** (starts nothing, moves nothing):
   ```bash
   cd ~/imitate_aria/packages/deploy
   ROS_DOMAIN_ID=7 pixi run --as-is -e station ros2 topic echo --once /right/arm/end_effector_pose
   ```
   You should see a `PoseStamped` in frame **`world`** (the flange, ~30 Hz). If the topic is missing, the controller
   isn't fully up. If the pose streams but the arm won't move, check the robot mode: a **Reflex**
   (`power_limit_violation`) can stop the arm while the pose still streams. The GUI's "Arm" light shows it.

The laptop speaks Fast DDS and the NUC CycloneDDS; that works because `config/station_env.sh` (pixi activation)
restricts Fast DDS to the laptop's 172.16.0.x address. A type hash shown as `INVALID` is normal.

---

## 3. Launching the deployment

### 3.1 Everything at once (normal use)
```bash
cd ~/imitate_aria/packages/deploy
pixi run --as-is -e station real-vision      # hand + camera + tracker + policy node + station GUI, domain 7
```
- The hand **moves to neutral on startup** (wrist to −9.75°).
- Closing the GUI window leaves the nodes running; **Ctrl-C** in this terminal stops all of them.
- To restart only the GUI (e.g. after a code change): leave `real-vision` running, close the window, then
  `ROS_DOMAIN_ID=7 pixi run --as-is -e station python -m deploy.station.app`.
- Variants: `pixi run --as-is -e station real` (no tracker); launch options `station:=false` (no GUI),
  `policy:=false`, `tracker:=true|false`, `calibrate:=true` (recalibrate the hand: fingers sweep through their
  full range).

### 3.2 Node by node (debugging)
Each node is its own process. Run them in separate terminals from `packages/deploy`:
```bash
export ROS_DOMAIN_ID=7
pixi run --as-is -e station python -m deploy.nodes.hand_node --ros-args -p calibrate:=false   # ORCA (moves to neutral)
pixi run --as-is -e station python -m deploy.nodes.oak_node --ros-args -p "cameras:=[oak_1]"   # camera(s)
pixi run --as-is -e station python -m deploy.nodes.tracker_node                                 # object points (GPU)
pixi run --as-is -e station python -m deploy.nodes.policy_node                                  # the only commander
pixi run --as-is -e station python -m deploy.station.app                                        # GUI
```
`deploy/components.py` defines which nodes `real-vision` starts, with which parameters.

### 3.3 Operating order in the GUI
1. **Header:** the "Connected" and "Arm: move" (green) pills. Check the Topic health card: hand ~100 Hz, arm ~30 Hz,
   oak_1 ~30 Hz.
2. **Cameras card:** the **Robot skeleton** overlay should sit on the real hand, and the Robot 3D card shows the
   arm + bracket + hand.
3. **Track objects** (Objects section): wait for "tracking"; the object points should sit on the cube and tray.
4. **Preview:** the policy runs, nothing moves. Watch the green targets and the metrics ("Arm clipped" = targets
   outside the workspace box).
5. **Stop**, then **Home** (confirm): the arm goes to `arm.home` at controller speed. Hand on the E-stop.
6. **Start** (confirm): the robot moves. Hand on the E-stop. **Stop** ends it.

### 3.4 Useful commands
```bash
# record everything except the raw images (a few MB/min); stop with Ctrl-C
ROS_DOMAIN_ID=7 pixi run --as-is -e station ros2 bag record -a -s mcap --exclude-regex "/oak_1/.*/image_raw" -o ~/bags/run_$(date +%F_%H%M%S)
# NEVER play a bag back on domain 7 (it contains robot commands). Replay on 42:
ROS_DOMAIN_ID=42 pixi run --as-is -e station ros2 bag play ~/bags/<name>
# read the current flange pose (e.g. to set a new arm.home: copy position + orientation (x, y, z, w))
ROS_DOMAIN_ID=7 pixi run --as-is -e station ros2 topic echo --once /right/arm/end_effector_pose
# test the GUI + policy without hardware (fake sensors; refuses domains 0 and 7)
ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/gui_check.py --policy --out /tmp/gui_check
```

---

## 4. Where things are

### 4.1 Branches
- **`control`**: the deployment station. **Work and run here.**
- `debug`: individual components reworked one at a time, plus the camera calibration tools
  (`packages/calibrate`) and `tools/focus_probe.py`.
- `foundationpose`: FoundationPose 6D-pose experiments (pixi env `pose`, which exists only on that branch).
- `aina` / `in-scene`: data recording and processing. `imitation_learning_force`: training.

### 4.2 Repository map (`control`)
```
CLAUDE.md                          full technical notes (architecture, hardware, hard-won networking facts)
DEPLOYMENT_HANDOUT.md              this file
packages/
  kinematics/                      robot spec + kinematics, numpy only (package `kinematics`)
    contract.py                    every ROS topic/service name
    hand.py                        ORCA joint order, ranges of motion (wrist -56.5..37), neutral pose (wrist -9.75)
    hand_points.py                 the 8 hand keypoints, hand mount, RobotHand (keypoints <-> flange pose + joints)
    orca_kinematics.py, hand_ik.py ORCA forward kinematics and fingertip IK
    arm_kinematics.py, urdf.py     Panda FK, URDF parser; *.urdf = robot models
  deploy/                          the robot side (pixi project)
    pixi.toml, pixi.lock           environments (default / hw / station) and tasks (real, real-vision, build-msgs)
    launch/robot.launch.py         what `real` / `real-vision` start
    config/
      station.yaml                 THE config: rates, workspace, arm.home, hand mount, cameras, tracker, policy
      cam_world_calib.json         camera intrinsics + pose in the table frame (Dec 9 calibration)
      world_base_calib.json        table frame -> robot base (Dec 9 hand-eye)
      orca/config.yaml             orca_core config (wrist range, neutral pose)
      orca/calibration.yaml        hand calibration (gitignored; per hand / power-up)
      fastdds.xml, station_env.sh  DDS profile + network restriction (needed to see the NUC)
    deploy/
      nodes/                       hand_node, oak_node, tracker_node, policy_node
      policies/                    point_track.py (the trained policy), core.py (model loading), chunking.py,
                                   vn_transformer.py (our model), models/aina.py (AINA's model), base.py
      vision/                      tracker: segmentation, CoTracker streaming, depth lifting, fusion, scheduler
      station/                     the GUI: app.py, bridge.py (ROS side), context.py, theme.py, overlays.py,
                                   robot_model.py, views/* (cards)
      hw/                          drivers: orca.py (hand), oak.py (camera)
      components.py, config.py     node list; station.yaml loader
    assets/robot/                  meshes for the GUI: Panda + ORCA (meshes.bin/json), bracket.stl, adapter.stl
    ros_msgs/franka_msgs/          messages-only franka_msgs (built by `build-msgs`)
    tools/                         fake_station.py, gui_check.py, compare_shots.py
    checkpoints/                   policy weights (gitignored; copy them, see 1.3)
  dashboard/web/                   the OLD web dashboard: no longer launched, to be deleted
raw_data/calib/                    calibration runs (gitignored); also in the imitate-data repo
```

### 4.3 Current robot configuration (2026-12-09, all in `station.yaml` unless noted)
- **Hand mount:** a 90° L bracket (`Franka_90deg_ORCAv2_revU`). Its leg's outer face is on the flange, the 8 mm
  adapter is on the base plate's inner face, and the ORCA sits on the adapter.
  `arm.T_flange_mount: [-0.09812, 0.0, 0.08196, 90, 0, 90]`; the meshes are drawn through `arm.parts`.
- **Wrist:** fixed. The policy always commands **−9.75°** (`policy.retarget.wrist_deg`, the middle of this hand's
  true range −56.5…+37°), and the arm takes all of the palm's orientation. The kinematics use the *measured* wrist
  angle, so sag is compensated.
- **Camera:** oak_1 only (`cameras.use`), fixed focus at lens **122** (focal scale interpolated, not measured),
  Dec 9 calibration.
- **Tracker:** cube 200 + tray 300 object points; prompts `rubiks cube`, `cardboard box`.
- **Policy:** `PointTrackPolicy`. The model is selected by `policy.model.module` + `policy.checkpoint`: our VN
  transformer (`deploy.policies.vn_transformer:Policy`) or AINA (`deploy.policies.models.aina:AinaPolicy`). The
  module and checkpoint must match. Chunk `lookahead_s` 0.8.
- **Workspace** (clips the flange only): x 0.07–0.75, y −0.40–0.40, z 0.05–0.60 m.

### 4.4 Recalibrating the hand (after a hand swap or replug)
Back up first, then position the arm so the hand swings freely (away from the table), and stop `real-vision`:
```bash
cd packages/deploy
cp config/orca/calibration.yaml ~/orca_calibration_backups/calibration_$(date +%m%d_%H%M).yaml   # (mkdir first)
pixi run --as-is -e hw python -c "
from orca_core import load_hand
h = load_hand(config_path='config/orca/config.yaml'); print(h.connect(interactive=False)[1])
h.calibrate(force_wrist=True)"
```
`force_wrist=True` matters: otherwise orca_core skips the wrist. Check the wrist's `motor_travel_measured` in
`calibration.yaml`: this hand's real travel is about **142°**. Much less means the sweep was blocked; repeat it.
orca_core maps the calibrated wrist stops onto `config/orca/config.yaml joint_roms.wrist` (−56.5, 37 for this hand).
If the wrist ratio was patched, set `joint_to_motor_ratios[1] = (upper − lower motor limit) / 93.5`. CLAUDE.md
("ORCA wrist calibration") explains how to verify against the camera.

---

## 5. Troubleshooting

| Symptom | Likely cause / fix |
|---|---|
| `unknown environment pose` | you're on `control`; the `pose` env exists only on `foundationpose` |
| `No module named deploy` on `debug`/`foundationpose` | those branches lack `deploy/__init__.py`: `export PYTHONPATH=~/imitate_aria/packages/deploy:~/imitate_aria/packages` |
| pixi hangs | you forgot `--as-is` |
| No arm pose / Start refused "no arm controller" | the controller isn't (fully) running on the NUC, or the laptop isn't on 172.16.0.x |
| Arm won't move but pose streams | Reflex / user stop: "Arm" light red or amber; recover in Franka Desk |
| Camera card "no frames" | `oak_node` not running (the GUI alone doesn't start it), or another process holds the OAK (only one can) |
| Skeleton overlay off the real hand | hand calibration stale (replugged? recalibrate) or wrong `arm.T_flange_mount` |
| `hand_node` refuses to start | no `config/orca/calibration.yaml` (copy it or calibrate) or no `dialout` membership |
| First preview faults "hand state stale" | should not happen anymore (model warm-up at load); if it does, Stop + Preview again |
| GUI shows wrong wrist angle | wrist calibration off: recalibrate with `force_wrist=True` and verify |

Open items (not done): a check on the bracket/fingertip height (only the flange is clipped); deleting the old web
dashboard; measuring oak_1's focal scale at lens 122 and recalibrating the camera.
