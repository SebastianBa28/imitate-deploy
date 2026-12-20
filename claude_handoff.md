# Claude handoff: native station GUI (2026-12-09)

Read `CLAUDE.md` first. Plan: `~/.claude/plans/zippy-crunching-hinton-of-55af3234-d1c3-4b1e-8a53-5ea5b783e1ea.md`.

## Where things stand
Branch `control`, nothing pushed. Commits today:
- `ea03faa` removed everything not needed to run the station: the data pipeline, the uv env, tests, tools, docs,
  DemoPolicy and the Processes card.
- `9ec02c8` ported debug's components:
  - `imitate_common` → `packages/kinematics`;
  - 4:3 fixed-focus OAK, split calibration, tracker TickScheduler;
  - policy commands `start|preview|stop|reset|home` with no step limits;
  - wrist −65 retargeting, `arm.home`, 500 object points;
  - `cameras.use: [oak_1]`.
- `273bba2` added robot meshes to the **web** dashboard: `packages/deploy/assets/robot/meshes.{bin,json}`, now
  reused by the GUI.
- `b7c3c4f` **native GUI, phase A**:
  - `packages/deploy/deploy/station/app.py` (`python -m deploy.station.app`, started by `robot.launch.py`);
  - `context.py` (`StationContext`: conf, bridge, store, health, events, `cams`, `robot_hand`, `prompts`,
    `run_command`);
  - `views/base.py` (`StationDock`: `refresh(now)`, `MIN_PERIOD_S`);
  - `views/controls.py` (Control / Topic health / Events docks);
  - the E-STOP bar + Esc;
  - `--screenshot PATH --after S`: renders hidden, saves `PATH` + `<stem>.<Dock>.png` GL grabs via `grab_gl`.
  - The bridge now keeps the latest object points (`latest_objects()`).
  - `SeriesStore` has `window/last/names`.

## Phases B–F (committed after b7c3c4f, gui_check 22/22 PASS)
Panels plug in through `app.DOCKS` ("module:Class"); a missing module shows a placeholder.
- **B, cameras: done, checked.** `views/cameras.py`, `overlays.py` (registry: `@overlay("Name")
  def fn(cam, data) -> [Points|Marker|Polyline]`, `project_base(cam, P)`), `imageutil.py` (`colorize_depth` →
  RGB). Projection round-trip error 1e-12 px on the real oak_1 calibration. At the arm home pose the robot
  keypoints are outside oak_1's image (expected).
- **D, metrics: done, checked** against the real policy_node in preview. `views/metrics.py` plots `metric.*`,
  `metric.tracker.*` and `derived.*_err`.
- **C, robot3d: done, checked** (flange FK 0.37 mm from arm.home, palm = flange_to_palm to 1e-16).
  `derived.arm_err`/`hand_err` are updated every GUI tick from `app.py`.
- **E, verify: done.** `packages/deploy/tools/fake_station.py` (hardware-free harness, refuses domains 0/7) and
  `tools/gui_check.py` (runs fake_station + policy_node in preview + the hidden GUI, then checks). Usage: `cd
  packages/deploy && ROS_DOMAIN_ID=46 pixi run --as-is -e station python tools/gui_check.py --policy --out DIR`.
  - Final run: **22/22 PASS**, with all seven panels built. That includes the warmed-up policy_node staying in
    preview, and 0 messages on the hand/arm command topics.
  - Screenshots: `/tmp/claude-1003/s/668964061105/scratchpad/agent_verify/gui*.png`.
  - Not exercised: Esc E-stop (the hidden window gets no key events).
  - Cosmetic: overlapping labels in Robot 3D (object names) and Hand ("thumb").
- **Lead fix** in `deploy/policies/core.py`: `PolicyCore` warms the model up at load. The first CUDA call blocked
  policy_node's executor > `hand.stale_s` and the first preview faulted "hand state missing or stale". Now load +
  warmup 0.53 s, predict 1.8 ms. Not yet re-verified end to end.

## Next steps (plan phases F, G)
1. **Robot test (user):** `cd packages/deploy && pixi run --as-is -e station real-vision`. Then check the
     camera rate, the overlays after Track objects, and the meshes following the real arm/hand; then Preview →
     Home → Start.
2. **G, only after the user confirms on the robot:**
   - Delete `packages/dashboard/`, `deploy/station/server.py`, `camera.py`.
   - Delete the `fastapi-core` / `websockets` deps. Keep `uvicorn`'s pin: orca_core needs it.
   - Delete the stale `station:` keys (`host`, `port`, `stream_hz`, `camera_hz`, `jpeg_quality`).
   - Update the docs.
   - Optionally drop `server.kinematics()`-only code.

## Gotchas
- `pixi run --as-is` always. `pixi install -e station` can fail on `kernels`: run `uv pip uninstall --python
  .pixi/envs/station/bin/python kernels` and retry (see CLAUDE.md).
- GL needs a real X display (`DISPLAY=:1`); Qt `offscreen` has no OpenGL. The `--screenshot` mode uses
  `WA_DontShowOnScreen`, so tests don't pop windows on the user's desktop.
- Test domains: 42 (lead), 43–46 (agents). **Domain 7 is the live robot**: the user had a `policy_node` running
  there during this work. Never touch processes you didn't start.
- A subscriber on `/right/arm/end_effector_pose_cmd` counts as an arm controller for policy_node (except a node
  named `station`): test tools must not subscribe there.
- The user wants concise answers, no speed/step limits on commands, and commits only as planned (never push
  unasked).
