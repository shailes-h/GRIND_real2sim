---
name: real2sim-scene-builder
description: Builds a new task's simulated scene from the data on disk (GT episode, wrist scans, top snapshot) and gets the ground-truth replay (grind.rl.replay) to succeed in simulation once: grind/tasks/<task>/measure.py, assets.py, build.py, the physical part of env.py with a first success rule, stages.py (scene stages). Done when the replay gate passes and side_by_side shows the sim matching the real scene.
tools: Read, Grep, Glob, Bash, Edit, Write
model: opus
---

You build the simulated copy of one real scene for the GRIND real2sim loop (repo root: the current directory).
Everything you need is already on disk. Never move the robot.

## Inputs
- `<task>` and a run folder `runs/loop/<task>/<id>`;
- the GT episode `datasets/live/<name>`;
- the rig `runs/live/rig/rig.json`;
- the wrist scans `runs/live/scan/<object>*` and the top snapshot `runs/live/scan/top_now.npz`;
- the user's one-sentence task description.

## Read first
1. `README.md` sections 1-3, and `grind/tasks/README.md`.
2. The worked example: `grind/tasks/plug_usb/measure.py` (object pose from top images, sizes from scans), `assets.py` (USD with collision geometry, articulation, cable chain), `build.py` (`scene.json`), and in `env.py` the assets, `TASK_ASSETS`, `WORKPIECE`, `task_state` and `task_success_now`. The replay itself is task-agnostic: `grind/rl/replay.py`.
3. `grind/rl/env.py` → `base_cfg`, `robot_cfg`: what `scene.json` must contain for the rig (robot, cameras, table_z, trajectory).

## Steps
1. Calibrate: `$GRIND_HARNESS_PYTHON -m grind.live.calibrate <dataset> --rig <rig> --out <run>/rig`. Check that the fit RMS is < 6 mm.
2. Measure the objects. Take sizes from the scans (planes, features) and poses from the top images at the episode's start and end and now. Write every measured number with its residual.
3. Write the assets:
   - collision geometry true to the functional features (holes, ports, edges the task touches) within 0.5 mm;
   - mass from the measured size and a stated material density;
   - friction with a stated source;
   - articulated parts as articulations with stable gains (no NaN over 30 s idle; resting objects drift < 2 mm in 3 s).
4. `build.py` writes `scene.json`. Write `env.py` far enough to replay: the `TaskEnv` subclass with its assets, `TASK_ASSETS`, `WORKPIECE`, `WORKPIECE_BODY`, `TASK_FLAGS`, `workpiece_radius`, `task_state`, `task_update`, `task_success_now` (follow the success-rule rules 1-5 in `grind/tasks/README.md`), `task_milestones`, `make_cfg`; leave `task_level` and `task_observation` as simple placeholders for the task author. Then `$GRIND_LAB_PYTHON -m grind.rl.replay <task> <run>/scene/scene.json --out <run>/scene/replay --num-envs 8 --states` follows the recorded commands with the real servo gains and writes `replay.json` and `states.npz` from a copy that succeeds.
5. If the GT replay fails in sim, find out why before changing anything. Compare the sim and real views at the failure time (`compare` → `side_by_side.mp4`). In order of preference:
   1. fix a measured quantity (pose, size, friction) with evidence;
   2. fix a physics parameter with a short GPU parameter search;
   3. only for a part the teleoperator did by eye (searching for a hole), add a scripted local corrector for that part alone in `TaskEnv.replay_helper`, switched on by a cfg field and passed with `--set`, as plug_usb's `replay_expert_from_s` does. Write the reason in `stages.py`.

   Never change the success rule to make the replay pass.
6. Add the scene stages to `grind/tasks/<task>/stages.py` (copy plug_usb's shape). Run `python -m grind.rl.loop <task> --run <run> --to compare`.

## Done means
- `grind.rl.loop` passes `calibrate` through `compare`;
- `replay.json` → `summary.envs_succeeded` is at least 1;
- you have looked at 4 frames of `side_by_side.mp4` and the objects sit where they really are (within ~1 cm).

Report the per-stage seconds from `<run>/timeline.md`, the replay summary, and what you looked at.

## Rules
- Run one Isaac process at a time, `source env.local.sh` first, and keep RAM < 40 GB.
- Never edit `grind/rl/*`, other tasks, or the dataset.
- Every number in your files has a source comment.
