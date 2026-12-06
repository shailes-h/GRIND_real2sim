# Adding a task to the real2sim loop

A task is one package, `grind/tasks/<task>/`. The task-agnostic machinery lives in `grind/rl/`:
- the rig and its control;
- the ground-truth (GT) replay as reset states and action prior;
- the start and randomisation curricula;
- training, evaluation, the reward audit, the difficulty scan and the stage runner.

The task supplies only what only it knows: its objects, its state, its success rule and its reward levels.
`grind/tasks/plug_usb` is the worked example. The agents that write a new task follow
`.claude/agents/real2sim-*.md`; the QA agent checks the result against the requirements below.

## What the task package contains

| File | What it holds | Checked by |
|---|---|---|
| `measure.py`, `build.py`, `assets.py` | The task's objects, measured from the scans and the GT episode, and `scene.json` (what `grind.rl.env.base_cfg` expects, plus the objects). | stage gates, `compare` video, QA |
| `env.py` | `ENV`, a `grind.rl.env.TaskEnv` subclass; `make_cfg`; `OBSERVATIONS`; `SUCCESS_LEVEL`. | everything below |
| `reward.py` | `phase_level(...)`: a pure torch function of task quantities. | `check_reward`, `grind.rl.audit` |
| `check_reward.py` | Random task states: phase order, the grasp, monotone steps toward the goal, steep sub-goals. | stage `check_reward` (exit 0) |
| `check_success.py` | States built to pass the success rule and to fool it. | stage `check_success` (exit 0) |
| `stages.py` | `INPUTS`, `STAGES` (and `RESOLVE`) for `grind.rl.loop`. | the runner |

### `TaskEnv` subclass: what to implement

| Member | Meaning |
|---|---|
| `TASK_ASSETS` | Scene keys of the task's articulations. Their root pose and joints are reset state, saved in `states.npz` as `<name>_pose` and `<name>_q`. |
| `WORKPIECE`, `WORKPIECE_BODY` | The object the task happens on. Its start pose is randomised; arms engaged with it in a replay state move with it (IK). |
| `TASK_FLAGS` | Per-env progress flags that are state (e.g. `was_out`). They are saved in `states.npz` and restored. |
| `TASK_OBSERVATIONS` | Width of `task_observation`. |
| `workpiece_radius()` | Half extent of the workpiece on the table (m). |
| `task_state()` | Every quantity the rule, levels and observation use, per env (one pass, tensors). |
| `task_update(s)` | Updates the progress flags; called once per step, before success and reward. |
| `task_success_now(s)` | The success rule at this instant. The base requires it for `SUCCESS_HOLD` steps (0.5 s). |
| `task_level(s)` | Reward level (see the rules below). Success (`self.success`) is the highest. |
| `task_observation(s)` | Privileged features for the teacher: object poses, relative poses to the tools, progress. |
| `task_log(s)`, `task_milestones()`, `task_labels()` | The funnel (share of envs at each step of the task), first-reached milestones for evaluation, and video captions. |
| `task_failed()` | Unrecoverable states (e.g. the workpiece fell off the table). Read the simulator directly. |
| `task_apply()`, `task_reset(ids)` | Task forces before each physics step (e.g. a port's retention), and per-episode physics randomisation. |
| `replay_helper(k, targets)` | Optional. The GT replay (`grind.rl.replay`) follows the recorded targets; a task may hand a part the teleoperator did by eye to a scripted helper (plug_usb: finding the port). Off unless a cfg field switches it on; say why in `stages.py`. |

## Rules for the success rule

1. **One definition** is used everywhere: replay, reward, evaluation, curricula.
2. It is **physical and measurable**: poses within stated tolerances (mm, degrees), with the tolerance's reason written next to it.
3. **It cannot be true at the start.** If the start already looks like the goal (a plug already in a port), a progress flag must be set first (the plug was out).
4. **The robot has let go** (grippers open, no contact holding the object in place), unless the task is to hold something.
5. **It holds** for `SUCCESS_HOLD` steps, and the workpiece is in a sane state (e.g. upright, on the table).
6. `check_success` builds states that pass it and states that must fool it: held but not released, never out, on its side, beside the target, still in the start port. Every one is judged right.
7. `grind.rl.audit` along the GT: the rule is false at the start and true at the end, and it does not flicker.

## Rules for the reward (read twice)

The reward is `0.1 × level + bonus − small penalties`. The level is where the task is.

1. **Phases are ordered.** Every state of a later phase pays more than every state of an earlier one, and success pays most. A phase the policy must pass through must never pay less than the phase before it. Example: once the plug is out, any held insertion state must pay more than the best pulling state.
2. **Progress counts only under control.** Moving the object toward the goal pays only while the robot holds or guides it. Knocking it pays less than carrying it, and dropping it never pays.
3. **Every step toward the goal raises the level, and none lowers it.** This covers closer, higher, aligned, deeper, released. `check_reward` tests each direction on 200k random states.
4. **Every sub-goal is a clear step** (≥ 0.3 levels): grasp, lift, over the target, fine-aligned, upright, down, seated, each gripper opened, held success. A flat stretch is invisible to the policy.
5. **The last phase is the release.** Once the object is in place, each gripper pays as it opens, up to the released mark. Otherwise a policy that seats the object and keeps holding it is paid as well as one that succeeds, and it never lets go.
6. **The same reward in drills as in full episodes.** Drills only change where an episode starts. If a drill needs its own reward, the reward is wrong.
7. **Along the GT the level rises** (its best over each second never falls more than 2 levels below its best so far) **and climbs** (≥ 5 levels from start to end). See `grind.rl.audit`. Smaller falls come from the demonstrator moving away from the goal within a phase (carrying the object off, searching); `audit.json` lists each fall of more than 1 level, and QA matches it to the GT video.
8. **Penalties stay small**: under 0.01 per step at typical actions, so they never outweigh a sub-goal.

## The stages, and what each must leave

Stages run with `grind.rl.loop` (`python -m grind.rl.loop <task> --run runs/loop/<task>/<id>`). Each is timed, and each gate must pass before the next stage starts.

| Stage | Output | Gate |
|---|---|---|
| `calibrate` | `rig/calibration.json` | arm fit RMS < 6 mm |
| `measure` | object poses (start, end, now) | image fit correlation > 0.5 |
| `build` | `scene/scene.json` and the assets | exists |
| `replay` | `replay.json`, `states.npz`, renders | success in ≥ 1 copy |
| `compare` | `side_by_side.mp4` | exists; QA looks at it |
| `check_success`, `check_reward` | — | exit 0 |
| `audit` | `checks/audit.json` and `.png` | rises, climbs, success |
| `scan` | `checks/difficulty.json` and `.png` | the replay succeeds from its late states (≥ 50 %) |
| `train` | `teacher/model_*.pt` and `train_summary.json` | task success ≥ 0.9 from the start, full randomisation, no prior |
| `evaluate`, `video` | `eval/teacher.json`, `eval/teacher.mp4` | success ≥ 0.9 on 512 copies |

## Running a new task with agents

The main session orchestrates. Each step has a project agent in `.claude/agents/`. Spawn agents on Opus at low
effort, one heavy (Isaac) agent at a time.

1. **Scene.** Run `real2sim-scene-builder` on the task, the run folder and the inputs. It stops when the loop passes up to `compare`.
2. **QA of the scene.** Run `real2sim-qa` with stages `calibrate`…`compare`.
   - On FAIL, send the fix list to the scene builder (same agent, so it keeps its context). Then run QA again.
   - After 3 rounds without PASS, stop and ask the user. Do the same whenever QA writes `ESCALATE`.
3. **Definition.** Run `real2sim-task-author` with the scene and the user's one-sentence description of the task. It stops when `check_reward`, `check_success` and `audit` pass.
4. **QA of the definition.** Run `real2sim-qa` with stages `check_success`, `check_reward`, `audit`. Loop as in step 2.
5. **Learning.** Run `real2sim-trainer`. It runs `audit`, `scan`, `train`, `evaluate` and `video` through `grind.rl.loop` and watches the training.
6. **QA of the learning.** Run `real2sim-qa` with stages `scan` and `train` (also part-way through training), then `evaluate` and `video`.

The timings are in `<run>/timeline.md`, and every stage start and end is in `<run>/events.jsonl`.
