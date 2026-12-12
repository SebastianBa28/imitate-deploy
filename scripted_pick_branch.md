# Branch `scripted-pick`: pick and place from one Aria demonstration

The task (`Untitled presentation.pdf`): use an Aria Gen 2 human demonstration to make a pick-and-place skill for
the Franka + ORCA hand, which still works after the supervisor moves the object and the tray. Evaluate it against
a fixed-waypoint replay.

This branch takes the **recommended starting point** of the task (slide 6): keyframes from the demo, hand poses
relative to the object and the tray, and a fixed ORCA grasp preset. It uses no learned model.

- **Started:** Muhan Sun, commit 71ed650 "first attempt" (2026-12-11/12), on `control-fp` (c18142e).
- **Extended:** on 2026-12-12 after the first robot runs (uncommitted; see the work log at the end).

All commands run from `packages/deploy`.

## Idea

A human demo is recorded with the Aria glasses. It is processed elsewhere into a LeRobot dataset holding, per
frame, the hand's keypoints and the object poses from FoundationPose. From one demo we take only a few numbers,
each relative to the object or the tray, so neither the glasses nor the demo's table need to line up with the
robot. On the robot, the same numbers are applied to wherever the tracker currently sees the object and the tray.

```
Aria demo ──(external processing: hand tracking + FoundationPose)──> dataset
   dataset ──tools/extract_skill.py──> config/skill_aria*.yaml            (once, offline)
   cameras ──FoundationPose tracker──> object + tray poses
   skill + poses ──ScriptedPickPolicy──> waypoints ──> Franka (MPC on the NUC) + ORCA hand
```

### What comes from the demonstration

Computed by `tools/extract_skill.py`, written to `config/skill_aria.yaml` for the cube:

| Quantity | Meaning | Frame |
|---|---|---|
| `grasp.pitch_deg`, `roll_deg` | how the palm is tilted at the grasp | the object / gravity |
| `grasp.yaw_to_face_deg` | where the fingers point, relative to the nearest cube face (0 for round items) | the object |
| `grasp.approach_dir` | the direction the palm comes from, before the grasp | the hand's heading |
| `lift.height_m` | how high the object is carried | above where it stood |
| `place.cube_in_tray_m` | where the object is released | the tray |

The keyframes are found automatically, or given by hand with `--frames`:

1. `grasp`: the fingers start to close (`observation.grasp`);
2. `approach`: the last frame before it with the palm 8 cm away;
3. `lift`: the first frame after the grasp with the palm 8 cm away again;
4. `place`: the last closed frame;
5. `release`: the first frame after it with the palm 8 cm away.

Without `--episode`, every clean demo in the dataset is ranked and the most typical one is used. The skill file
also keeps the wrist pose at each keyframe, relative to the object or the tray, so a human motion can be traced
to the robot motion it produces (a required deliverable).

### What the robot decides itself

- **The finger postures and where the object sits in the hand:** `config/scripted_grasp.yaml` for the cube,
  `config/scripted_grasp_tin.yaml` for the tin. The fingers are not retargeted from the human.
- **Speeds, clearances, tolerances, timeouts:** `policy.scripted` in `config/station_scripted.yaml`.
- **Adapting the demo to the robot's reach,** each step logged per run (`plan`):
  - the finger direction is the cube face closest to the preferred direction;
  - the palm tilt is reduced step by step if the fingers would hit the table or the tray;
  - the approach is made at least 60° steep;
  - every waypoint must lie inside `arm.workspace`.

## Perception

- The FoundationPose tracker (`deploy/vision/fp_tracker.py`) registers each object's mesh after Grounding DINO +
  SAM 2 segmentation, then tracks it in both OAK cameras and fuses the two views.
- It publishes fixed surface points per object (`config/meshes/<object>_points.npy`, moved by the pose). The
  policy recovers each pose by a rigid fit.
- Symmetric objects are kept mesh-z-up: the cube has 24 symmetric orientations, the tray 2, the tin and the
  bowl 4 each.
- The poses are read only:
  - in `locate`, before the arm moves (averaged over 1 s, refused if they move or make no sense);
  - after the lift, to check the grasp;
  - at the end, to check the tray.

## Execution (`deploy/policies/scripted_pick.py`, `ScriptedPickPolicy`)

**Phases:**
1. `detect`: re-register the objects;
2. `locate`: average the poses, check them, plan;
3. `rise` / `above`: to the start of the approach at travel height;
4. `aim`: stop 4.5 cm back along the approach (8 cm for the tin) and correct there;
5. `descend`;
6. `close`;
7. `lift`;
8. `check`;
9. `transport`;
10. `place`;
11. `release`;
12. `retreat`;
13. `verify`.

Every arm move is a straight line with a minimum-jerk profile. A move must be confirmed by the measured pose,
otherwise the run stops with a fault. It never carries on from the wrong place.

**Aim correction** (added 2026-12-12):
- *The problem:* the arm settles 6–13 mm / 3–10° off its command, steadily and depending on the pose. That is
  3–4 cm at the grasp point, about 20 cm from the flange, and it made every first grasp miss.
- *The fix:* the precise moves (`aim`, `descend`, `transport`, `place`) measure the error at the grasp point,
  using the measured flange pose and the hand model. Once the arm has settled, they push the command past the
  target by 0.8 × that error, until the grasp point is within 5 mm.
- The correction is made at `aim`, clear of the object, then kept through `descend` (and through `place` after
  `transport`). Each run logs it (`aims`).

**Recovery** (reworked 2026-12-12):
- *Checking the grasp:* after the lift, `check` asks whether the tracked object rose at least 2.5 cm. While the
  hand covers the object its tracked pose is dragged, so it is only read up there.
- *A miss:* the hand reopens in place, and the policy plans again from there with the running tracker. If the
  tracked object drifted more than 1.5 cm, it re-registers first. If neither works, the arm goes back to the start
  pose and detects there.
- *Time limit:* a retry only happens if enough of the 90 s trial limit is left.
- The first version lowered the hand with the fingers still closed, and its lift check gave false misses.

**`policy_node` additions** (Muhan): a policy can command the tracker (`tracker_command`), skip the stale-points
check (`checks_objects_itself`), end a run (`finished`), and is told when a run is stopped (`ended`).

## Evaluation

- **Baseline:** `config/station_fixed.yaml` (`method: fixed`) replays the flange waypoints of one successful run
  at the nominal layout, from `config/fixed_waypoints.yaml`.
  - Same phases, grasp, speeds and start pose as our method.
  - No perception, so no grasp check and no retry.
  - The nominal is recorded with `tools/trials.py nominal`, or `nominal --last` for a run judged a success by
    eye.
- **Trial log:** every run appends a JSON line to `.cache/scripted_runs*.jsonl` with method, outcome, duration,
  phase, retries, poses, plan and corrections.
  - `tools/trials.py label --layout N --success | --fail "why" [--intervention] [--exploratory]` records your
    judgement.
  - `tools/trials.py table` makes the Markdown table, with counts per method and the 90 s limit applied.
- **Offline check:** `tools/scripted_dryrun.py` runs the policy against a fake arm (which lags and settles off
  its command like the real one), a fake hand and a fake tracker. It covers:
  - the 96 lab-demo layouts (`tools/scripted_layouts.json`);
  - layouts moved 5–10 cm, both methods;
  - rotated layouts;
  - failure cases: miss, dragged miss, always miss, stuck arm, lost or moving objects, out of reach.

  It checks the logic, geometry and reach, **not** whether the real fingers hold the object. Use
  `IMITATE_DEPLOY_CONFIG=...` to test another task.
- **On-robot debugging:**
  - `tools/capture_grasp.py`: camera frames + state during descend and close;
  - `tools/record_run.py`;
  - `tools/record_hand_posture.py`: read a posture shaped by hand, torque off.

## Several tasks

Each task is one config extending `station_scripted.yaml`, with its own prompts, meshes, skill file, hand file
and run log:

| Task | Config | Demo |
|---|---|---|
| Cube → cardboard box | `config/station_scripted.yaml` | `dataset` episode 79 (`lower_table_dec10_84`) |
| Tin can → metal bowl | `config/station_scripted_tin.yaml` | HF `RWR-Imitate/imitate-demo` episode 2 (`cilinder+bowl_dec12`) |

- The GUI's Policy card has a **Task** dropdown (`station.profiles`). `policy_node` and the tracker reload the
  chosen config in place, while idle, in about 5–11 s; then click Track objects.
- For a dataset with several objects, `extract_skill.py --objects tin,bowl --slots "tin can,metal bowl"`.
- For round items, `--round`: no faces, so only the centre is used and the preferred finger direction.

## Running it

```bash
IMITATE_DEPLOY_CONFIG=config/station_scripted.yaml pixi run --as-is -e pose real-fp    # or station_fixed / station_scripted_tin
# GUI: Track objects (or let Start detect), Home, Start. After each run:
python tools/trials.py label --layout 1 --success
python tools/scripted_dryrun.py                                                          # offline
python tools/extract_skill.py DATASET --episode N                                        # new skill from a demo
```

## Status (end of 2026-12-12)

- **Cube:** works on the robot. 16 exploratory runs on 5 wide layouts, all in the tray by eye. Formal trials not
  run yet: freeze, then 5 unseen layouts × 3 runs × 2 methods.
- **Tin:** perception and aiming are fixed; the grasp has failed so far. The latest wrap posture is untested on
  the robot.
- **Known limitations:**
  - the end-of-run "is it in the tray" check reads a stale tracked pose and is often wrong;
  - shiny objects track poorly (the bowl's fit is ~0.2);
  - the arm's settling offset drifts during a session (from 30 to over 40 mm at the grasp point);
  - nothing is committed yet.

## Files

| File | What |
|---|---|
| `deploy/policies/scripted_pick.py` | the policy (phases, planning, aim correction, recovery, run log) |
| `tools/extract_skill.py` | demo → skill file |
| `config/skill_aria.yaml`, `skill_aria_tin.yaml` | the extracted skills |
| `config/scripted_grasp.yaml`, `scripted_grasp_tin.yaml` | finger postures + grasp point |
| `config/station_scripted.yaml`, `station_scripted_tin.yaml`, `station_fixed.yaml` | task configs (aria, baseline) |
| `config/fixed_waypoints.yaml` | the baseline's nominal waypoints |
| `config/meshes/{cube,tray,tin,bowl}.obj` + `_points.npy` | meshes and tracking slots |
| `tools/trials.py` | nominal waypoints, labels, results table |
| `tools/scripted_dryrun.py`, `scripted_layouts.json` | offline check |
| `tools/capture_grasp.py`, `record_hand_posture.py` | on-robot debugging |
| `deploy/nodes/policy_node.py`, `fp_tracker_node.py`, `vision/fp_tracker.py`, `station/` | policy/tracker hooks, task switching, GUI |

---

# Work log, 2026-12-12

Branch `scripted-pick` (Muhan's commit 71ed650 "first attempt", on `control-fp` c18142e). **Nothing below is
committed yet.** Commands run from `packages/deploy`.

### Summary

- The cube pick and place now works on the robot from varied layouts. 16 exploratory runs on 5 wide layouts all
  ended with the cube in the tray, judged by eye. The robot's own end check was not reliable, see Open items.
- Four things made it work:
  - **Desk setting:** the Franka Desk end-effector transform was cleared.
  - **Aim correction:** the arm settles 3–4 cm off at the grasp point, and the policy now corrects for it.
  - **Recovery:** a miss is detected by the cube's height after the lift; the hand then reopens in place and
    plans again.
  - **Tracker:** the camera fusion no longer flips between views.
- The comparison baseline (fixed-waypoint replay) is set up. Its nominal layout is recorded.
- A second task: **tin can → metal bowl**, from a new Aria demo. It was run on the robot several times. Tracking
  and aiming are fixed now, but the grasp itself has not yet worked. The latest change (a wrap posture shaped on
  the hand) is untested on the robot.
- The GUI can switch between tasks (cube / tin) without restarting the station.

### Robot setup problems found

| Problem | Cause | Fix |
|---|---|---|
| Hand closed ~8 cm above the cube | Franka Desk end-effector transform `f_t_ee` was set to 0.13 m | Cleared in Desk (it must stay cleared) |
| "locate: the cube or the tray is moving (6 mm)" | The cube's tracked pose flipped between one camera alone and the two-camera average (5–8 mm jumps). A camera left out is restarted from the fused pose, so it kept crossing the agreement limit | `vision.fp.agree_mm: 25`, `agree_deg: 30` in `station_scripted.yaml`. New tracker metric `diff.<object>` = [mm, deg] between the two cameras |
| Hand aimed short / behind the cube; first grasps always missed | The arm settles 6–13 mm / 3–10° off its command (steady after 1–2 s of lag, pose dependent), which is 3–4 cm at the grasp point ~20 cm from the flange. Not latency, not payload (1.35 kg checked against the external force estimate) | Aim correction, see below |
| Corrections capped out late in the day (aborted runs) | The arm's offset grew from ~30 to >40 mm (cap 40) | `max_correction_m: 0.07`, `reach_tol_deg: 20` |
| CycloneDDS "string data is not null-terminated" spam on the NUC | Humble nodes can't decode our Jazzy `/parameter_events` | Harmless; not changed |

### Policy changes (`deploy/policies/scripted_pick.py`)

- **Aim and correct at the grasp point.**
  - A new `aim` phase stops `aim_back_m` (4.5 cm) back along the approach.
  - Once the arm has settled (moved < 1.5 mm / 0.3° over 0.5 s), it pushes the command by 0.8 × the remaining
    grasp-point error, about once a second, until the grasp point is within 5 mm.
  - `descend` keeps that correction. `transport` → `place` work the same way.
  - Logged per run as `aims`.
  - On the robot: typically 2–3 corrections in 3–5 s.
- **Recovery redesigned.**
  - After the lift, `check` asks whether the tracked cube rose at least 2.5 cm (`miss_height_m`).
  - If not, the hand reopens in place and the policy plans again from there. It re-registers first if the
    tracked cube drifted more than 1.5 cm.
  - Each retry happens only if enough of the 90 s budget is left.
  - The old lift check gave false misses, because the hand covers the cube, and its retry came down with the
    fingers closed.
- **Round items** (`grasp.round` in the skill file): no faces, so the preferred finger direction is used, in
  15° steps around it. A can's axis isn't used for the tilt check.
- **Start checks:**
  - steadiness is measured at the object centres, not at the mesh origins;
  - the "same table" check compares undersides, because the tin is tracked upside down.

### Evaluation setup (task slides: `Untitled presentation.pdf`)

- **Baseline:** "fixed robot-frame waypoint replay that works at the nominal layout" (slide 4). It is
  `config/station_fixed.yaml`, replaying `config/fixed_waypoints.yaml`.
- **Nominal layout:** cube (x 0.431, y 0.115), tray (0.419, −0.074), base frame.
  - Waypoints from the run at 20:01:53, written by `tools/trials.py nominal --last`. That option is new: it uses
    the last run when it was judged a success by eye, since the robot's end check had missed the cube.
- **Protocol notes:**
  - test layouts must be unseen, so not the nominal;
  - both methods run on the same layouts, 3 runs each;
  - let the robot finish its 3 s check before resetting;
  - label every run with `tools/trials.py label`.
- **Range question for the supervisor:** the 5–10 cm move range is written on the live-demo slide only. Ask
  whether it also applies to the 15 recorded runs.
- **Exploratory runs (not counted):** 5 wide layouts (cube y −0.17…+0.23 m), 16 runs, all in the tray by eye.
  - These moves are larger than 5–10 cm.
  - Several runs logged "cube not seen in the tray" because the cube was removed before the check ran.

### Second task: tin can → metal bowl

**Data.**
- Demo dataset: Hugging Face `RWR-Imitate/imitate-demo`, downloaded to `datasets/imitate-demo` (gitignored).
  5 episodes; objects: cube, metal bowl, red bull can, tin can.
- Episode 2 (`cilinder+bowl_dec12`) is the clean tin demo.
- Meshes in `config/meshes/`, from `demos/`:
  - `tin.obj`: 6.5 cm across, 7.1 cm tall;
  - `bowl.obj`: 20 cm across, 7.8 cm deep;
  - plus their `_points.npy`.

**Extracting the skill.**
- Command: `tools/extract_skill.py DATASET --episode 2 --objects tin,bowl --mesh-dir ../../demos --slots "tin can,metal bowl" --round --static-tray --out config/skill_aria_tin.yaml`
- New options:
  - `--objects`, `--mesh-dir`, `--slots`: choose the item and tray in a dataset with several objects;
  - `--round`: use only the item's centre;
  - `--static-tray`: use the bowl's median pose where it is hidden.
- Demo tracking problems:
  - the tin's orientation was unreliable (84–157° tilt), its centre was fine;
  - the bowl was lost at the release frame;
  - after the release, the tin's pose froze on the bowl's rim (checked in the overlay video).
- Result:
  - palm pitch 24.8°, roll 18.3°;
  - approach [−0.32, 0.36, 0.88];
  - lift 9.5 cm;
  - release 1–2 cm from the bowl's centre.

**Config `config/station_scripted_tin.yaml`.**
- Extends the cube config.
- Prompts "tin can" / "metal bowl".
- Own run log `.cache/scripted_runs_tin.jsonl`.
- `steady_mm: 15`: the shiny bowl and tin jitter 5–10 mm while still; bowl fit ~0.2, `oak` only.
- `squeeze_deg: 25`.
- `aim_back_m: 0.08`.
- `hand_file: config/scripted_grasp_tin.yaml`.

**Grasp iterations on the robot.** Frames from `tools/capture_grasp.py` with the hand model drawn on:

1. **The cube's grasp.**
   - Result: the tin slid away as the fingers closed.
   - Seen in the frames: the hand sat at the top of the taller tin, the fingers wrapped over the rim, and the
     thumb pressed high on the near side.
2. **Grasp point 15 mm lower, 5 mm toward the thumb.**
   - Result: the open fingertips hung level with the lid at the aim, and the aim corrections pushed the tin
     away (2.5 cm before the descent began).
   - Change: aim 8 cm back.
3. **Aim 8 cm back.**
   - Result: the aim and descent were clean, with the fingertips 15–25 mm above the lid. The close still
     failed: the cube's pinch curls the fingers against the near side while the thumb barely opposes.
   - Attempt 1 pushed the tin away. Attempt 2 lifted it, and it dropped out during transport.
4. **Now: the grasp posture shaped on the hand around the tin** (torque off), read with the new
   `tools/record_hand_posture.py`.
   - It is a wrap, and four fingertips sit 1–6 mm from the can's surface.
   - New grasp point, fitted to them: [−0.002, 0.063, 0.128] in the palm frame.
   - New open posture, chosen in the hand model:
     - fingers straight, thumb half closed;
     - the open hand clears the tin by 23 mm on the way down;
     - the thumb and middle finger meet the tin together (49 / 46 % of the close), the ring and index after.
   - **Not yet run on the robot.**

### GUI: choose the task while running

- The Policy card has a **Task** dropdown, listing `station.profiles` from `station_scripted.yaml`:
  "Cube → cardboard box", "Tin → metal bowl".
- Choosing one makes `policy_node` and the tracker load that config in place. This only works while idle.
- The tracker keeps its networks loaded, so a switch takes 5–11 s. Then click Track objects.
- Configs that aren't on the list are refused.
- Tested on a test domain (switch, switch back, refusal) and with the headless GUI check. Not yet clicked on the
  real station.
- A restart is still needed after editing a config or a hand file.
- Implementation:
  - `profile <config>` command for `policy_node` and `fp_tracker_node`;
  - `FoundationPoseTracker.set_objects`;
  - `config.profiles` / `current_path`;
  - the GUI's object names follow the tracker's state.

### Tools added or changed

- `tools/capture_grasp.py` (new):
  - saves camera frames and the robot state during `descend` and at the end of `close`;
  - read-only; stop it with `touch OUT/stop`.
- `tools/record_hand_posture.py` (new):
  - averages the hand joints while you shape the hand, torque off;
  - prints a `grasp:` posture and, for round objects, the fitted `object_in_palm_m`;
  - read-only.
- `tools/trials.py nominal --last`.
- `tools/scripted_dryrun.py`:
  - follows `IMITATE_DEPLOY_CONFIG`;
  - its fake arm settles off its command like the real one;
  - new "miss, dragged" case.

### Offline dry run (`tools/scripted_dryrun.py`) at the end of the day

| Config | Lab layouts | Moved 5–10 cm (aria / fixed) | Rotated | Failure cases |
|---|---|---|---|---|
| Cube (`station_scripted.yaml`) | 89/96 | 40/40 / 0/40 | 60/60 | all pass |
| Tin (`station_scripted_tin.yaml`) | 92/96 | 40/40 / 0/40 | 60/60 | all pass |

The dry run checks logic, geometry and reach, not whether the real fingers hold the object.

### Open items

- Try multiple objects at a time
