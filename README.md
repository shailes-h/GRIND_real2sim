# GRIND real2sim: live rig → simulation → policy → rig

A real bimanual YAM rig is measured into a simulated copy of the scene. The recorded ground-truth (GT) episode is
replayed in that copy until it succeeds there by a clear rule. Thousands of randomised copies then train a policy:
first a teacher that sees the simulator's state, then a light vision student distilled from it. The student runs
on the real robot, and what it does there feeds the next round of simulation updates.

The first task is **plug_usb**: pull a USB plug out of its port on a hub and seat it again.
Success, the same rule in replay, reward and evaluation: the plug is seated in a USB-A port (after having been
out of every port) and both grippers are open, for 0.5 s, with the hub upright. `check_success` tests the rule on
states built to pass it or fool it.

```
rig ──identify──► rig.json ──record──► GT episode ──calibrate──► camera + arm poses
 │                                                                    │
 └─scan / snapshot (look, no grasping)──► measure ──► build ──► scene.json
                                                                       │
             replay (GT in sim, success) ──► states.npz ──► train (teacher, PPO, 2048 copies)
                                                                       │
                       deploy (real robot) ◄── evaluate ◄── distill (vision student)
                            │
                            └──► logs → update the scene → train again
```

On the rig the robot only looks at and lightly touches the scene. Everything that handles the plug happens in
simulation.

## Requirements

- Linux and an NVIDIA GPU. Tested on 1× RTX 5090 with 60 GB RAM.
- The rig:
  - two YAM arms on SocketCAN;
  - two STAR Arm 102 leaders for teleoperation;
  - a RealSense D435 over the table and a D405 on each wrist.
- Four Python environments:

| Environment | What it runs | How |
|---|---|---|
| `.venv-live` | `grind.live.identify` (CAN, cameras, leaders) | `uv venv -p 3.11 .venv-live`, then `uv pip install -p .venv-live -e third_party/lerobot -e third_party/lerobot/i2rt pyrealsense2 python-can` |
| `.venv-lerobot` | recording, scans, snapshots, deployment (robot I/O) | `uv venv -p 3.10 .venv-lerobot`, then `uv pip install -p .venv-lerobot -e third_party/lerobot -e third_party/lerobot/i2rt pyrealsense2 trimesh` |
| `$GRIND_HARNESS_PYTHON` | calibration, measurement, scene build, comparison, tests | `setup/harness.sh` |
| `$GRIND_LAB_PYTHON` | simulation and training: Isaac Lab 3.0 on Isaac Sim 6.2 with rsl_rl | see below |

Install Isaac Lab once, in its own environment:

```sh
git clone --depth 1 --branch v3.0.0 https://github.com/isaac-sim/IsaacLab.git ../IsaacLab-3.0
(cd ../IsaacLab-3.0 && UV_PROJECT_ENVIRONMENT=$PWD/../envs/rclab uv sync --extra isaacsim --extra rsl-rl)
echo "export GRIND_LAB_PYTHON=$PWD/../envs/rclab/bin/python" >> env.local.sh
```

In `.venv-lerobot`, torch has no kernels for the RTX 5090, so `deploy` runs the policy on the CPU. That takes a
few milliseconds per step.

## Setup (once)

```sh
git clone --recurse-submodules git@github.com:shailes-h/GRIND_real2sim.git && cd GRIND_real2sim
setup/harness.sh                                  # writes env.local.sh
sudo bash grind/live/setup_host.sh                # CAN up on plug-in, serial access for the leaders
source env.local.sh                               # sets OMNI_KIT_ACCEPT_EULA=YES as well
```

## 1. The rig and the GT episode

```sh
.venv-live/bin/python -m grind.live.identify --out runs/live/rig            # names arms, cameras, leaders (moves each arm ~5 cm)
.venv-lerobot/bin/python -m grind.live.commands runs/live/rig/rig.json --task "plug the usb" --root datasets/live/usb_plug
```

`commands` prints three commands, which you run yourself:
- the follower servers;
- the teleoperated recording: `grind.live.record`, which keeps going through dropped leader replies and late camera frames;
- its replay.

## 2. Measure the scene (no calibration step, no grasping)

```sh
python -m grind.live.calibrate datasets/live/usb_plug --rig runs/live/rig/rig.json --out runs/live/rig
.venv-lerobot/bin/python -m grind.live.scan --centre 0.26 -0.25 --axis-deg -104 --out runs/live/scan/hub
.venv-lerobot/bin/python -m grind.live.snapshot --out runs/live/scan/top_now.npz
python -m grind.tasks.plug_usb.measure --dataset datasets/live/usb_plug --top-now runs/live/scan/top_now.npz \
    --scans runs/live/scan/hub --out runs/live/scenes/plug_usb
python -m grind.tasks.plug_usb.build --dataset datasets/live/usb_plug --out runs/live/scenes/plug_usb
```

| Step | What it does |
|---|---|
| calibrate | Registers the arms' posed URDF meshes to the top camera's depth over the recording. This gives the top camera's pose and the right arm's base relative to the left. |
| scan | One arm moves its wrist D405 around the object, staying 5 cm above it, and keeps RGB-D and joint states. Every move is planned and checked by `grind.live.robot`. Add `--dry-run` to plan without moving. |
| snapshot | Takes top-camera frames of the scene as it is now. |
| measure | Reads the hub's size from the scans (table and top-face planes, switch and port features). Fits its pose in the top images of the episode's start and end and of now. Corrects the wrist-camera mounts. |
| build | Writes `scene.json`: table, hub pose, cameras, robot start, the GT trajectory and assets. Pure Python. |

## 3. GT replay: success in simulation

```sh
$GRIND_LAB_PYTHON -m grind.rl.replay plug_usb runs/live/scenes/plug_usb/scene.json \
    --out runs/live/scenes/plug_usb/replay --num-envs 8 --states --video --set replay_expert_from_s=55
python -m grind.rl.compare runs/live/scenes/plug_usb/replay --dataset datasets/live/usb_plug
```

The replay works as follows:
- The arms follow the recorded joint commands through the real servo gains. Where the real arm pressed (the left gripper holding the hub down), the simulated one presses as hard.
- The teleoperator found the port again by searching around the real hub. The simulated hub is a few millimetres off, so that search misses. From 55 s on, a scripted inserter (`expert.py`) takes the right arm until the recorded release (`PlugUsbEnv.replay_helper`, switched on by `replay_expert_from_s`).
- It writes:
  - `replay.json`, the reward level, success rule and milestones per frame, and when each milestone and success first came;
  - `states.npz`, every frame's simulator state from a copy that succeeded. These are the reset states for training.
- With `--video` it also renders the three cameras of the first copy that succeeded, and `compare` lays them beside the real ones in `side_by_side.mp4` / `.png`. `--video-every 3 --video-scale 0.5` gives 10 fps at 320 × 240 for viewing; the default is the student's 128 × 96.

On the first rig: the plug comes out at 35 s and is reseated at 61 s. Success comes at 82 s in half of the
copies; GPU physics is not bit-exact, so the copies differ. The simulated hub ends within 1 cm of the real hub's
final pose.

## 4. Train in simulation

The whole loop from the data on disk is one command. Each stage is timed and gated (`grind.rl.loop`, see
`grind/tasks/README.md`):

```sh
$GRIND_HARNESS_PYTHON -m grind.rl.loop plug_usb --run runs/loop/plug_usb/<id>          # calibrate ... video
$GRIND_HARNESS_PYTHON -m grind.rl.loop plug_usb --run runs/loop/plug_usb/<id> --status
```

Stages: `calibrate`, `measure`, `build`, `replay`, `compare`, `check_success`, `check_reward`, `audit`, `scan`,
`train`, `evaluate`, `video`. `<run>/timeline.md` has the seconds per stage; `<run>/events.jsonl` has a line at
every stage start and end. The learning stages one by one:

```sh
S=runs/live/scenes/plug_usb/scene.json D=runs/live/scenes/plug_usb/replay/states.npz
$GRIND_LAB_PYTHON -m grind.rl.audit plug_usb $S --demo $D --out audit.json --plot audit.png
$GRIND_LAB_PYTHON -m grind.rl.scan plug_usb $S --demo $D --out difficulty.json --plot difficulty.png
$GRIND_LAB_PYTHON -m grind.rl.train plug_usb $S --demo $D --num-envs 16384 --prior --drill 0.5 --init-std 0.05 \
    --gripper-std 0.2 --dr-start 0.3 --end-on-success --stop-at 0.9 --out runs/live/policies/plug_usb/teacher
$GRIND_LAB_PYTHON -m grind.rl.evaluate plug_usb $S --teacher runs/live/policies/plug_usb/teacher/model_N.pt --demo $D
$GRIND_LAB_PYTHON -m grind.tasks.plug_usb.distill $S --teacher runs/live/policies/plug_usb/teacher/model_N.pt \
    --num-envs 256 --demo $D --out runs/live/policies/plug_usb/student
```

What is task-agnostic, in `grind/rl/`, and what a task supplies is listed in `grind/tasks/README.md`, together
with the rules for success rules and rewards. The agents that write a new task, and the QA agent that checks them,
are defined in `.claude/agents/`.

**Checks before training**
- `audit`: every frame of the successful replay is put back in the simulator. Along it, the reward level must never fall more than 1 level below its best so far, it must climb at least 5 levels, and the success rule must be false at the start, true at the end and hold without flickering.
- `scan`: the replay's own actions from every second of the replay, the arms jolted as in drills. It gives success against start time, and the hard sections are where that drops. The replay must still succeed from its last 3 s (≥ 50 %), or the scene is wrong.
- `check_reward` (task-specific, random states): phase order, the grasp, monotone steps toward the goal, steep sub-goals.
- `check_success` (task-specific): states built to pass or fool the success rule.

**Teacher**
- PPO on privileged state: joints, hub, plug and task progress.
- Actions are target steps at 30 Hz: at most 0.03 rad per arm joint and 0.15 of the gripper opening (the
  teleoperator's fastest gripper command was 0.14 per frame).
- **Starts.** Each episode starts at the recorded start or, as a drill (`--drill` of them), at a replay state, with
  the arms' targets jolted (`--drill-noise`, 0.01 rad) and without the prior. Drills start where the **start
  curriculum** sends them: the replay is cut into 1 s bins, and each bin keeps the success rate of the drills started
  in it. Starts are drawn from bins that are neither mastered (> 90 %) nor hopeless (< 10 %), plus a 5 % floor for the
  rest (after Florensa et al. 2017). The hard sections get the practice without being named. Logs:
  `drill_frontier_from_s`, `drill_frontier_bins`, `drill_mastered_bins`.
- **Domain randomisation.** The hub's start pose is randomised by ±5 cm and ±30° at full range. In replay states,
  an arm near the hub (within its half-diagonal + 3 cm) moves with it by IK (`grind.rl.retarget`), while an arm away
  from it stays put. `--dr-start 0.3` starts at 30 % of the range and widens it by 10 % whenever episodes at the edge
  of the present range succeed at least 0.8 times as often as all of them (`grind.rl.curriculum.Ramp`; log
  `dr_scale`). Also randomised: the plug's retention force (4–12 N).
- Both curricula are saved beside every checkpoint (`model_N.curriculum.json`), and `--resume` continues them.
- The reward follows the task's phases:
  1. reach, grasp and pull out;
  2. bring the tip over a port, aligned, and push it down;
  3. open both grippers.

  Each phase pays more than the one before, success pays most, and the first success adds a bonus. Lifting and
  inserting pay only while the right gripper holds the plug, so knocking it out pays less than pulling it. Once the
  plug is seated, each gripper pays as it opens, up to the released mark. With `--end-on-success` an episode ends at
  success and is paid what holding the success would have earned, so no simulation is spent on holding it.
- **Action prior** (`--prior`, after [APEX](https://github.com/marmotlab/APEX)): after each policy step, the
  targets are pulled half way toward the successful replay's targets at the frame the episode is at. The
  reference arms are moved with the hub by IK. The pull is full for `--prior-hold` iterations and fades out over
  `--prior-decay`; while it lasts, following it is rewarded too. After that the policy acts alone, as on the robot.
- **History** (`--history 3`): the policy sees the present observation, the last 3 and its last 3 actions. A
  checkpoint trained without history is widened on `--resume` (new inputs start at zero weight, same policy).
- **Exploration noise matters at the port.** With the full prior from states after the pull, 21 % of episodes
  succeed; Gaussian action noise of 0.05 (1.5 mrad per step) brings that to 2 %, and 0.2 to 0 %. The port leaves
  about 0.6 mm. `--init-std` sets the arms' starting noise; `--gripper-std` sets the grippers' (opening both takes big steps).
- **Stop.** `--stop-at 0.9` ends training once episodes from the recorded start succeed 90 % of the time (running
  mean), with the prior gone and the randomisation at full range, for 20 iterations. `train_summary.json` records
  why it stopped and how long it took.
- With `--demo`, the policy keeps the replay's clock: an episode started at a replay state is that far into the
  task, and every episode ends 5 s after the replay's last frame. `evaluate` takes the same `--demo`, starts every
  episode at the recorded start with the hub randomised over its full range (`--dr-scale`), and reports when each
  milestone (`plug_out`) and success came. `evaluate --drill FROM TO` measures drills in a fixed window.
- Training logs the insertion funnel: `out_in_grasp`, `over_port`, `fine_aligned`, `seated_after_out`, `seated_released`.
- Throughput (1× RTX 5090, 240 Hz physics, 30 Hz policy):

| Copies | Policy steps/s |
|---|---|
| 2048 | 8.9k |
| 4096 | 15k |
| 8192 | 24k |
| 16384 | 33k |

**Student**
- Sees only what the real robot has:
  - the top and both wrist cameras, rendered at their measured poses and lenses at 128 × 96, with colour, brightness and noise randomised;
  - joint angles and velocities;
  - its last targets;
  - the time;
  - the same proprioception for the last 3 steps and its last 3 actions (`--history`, set by the teacher).
- Network: a frozen DINOv3 ViT-S/16 (21.6 M parameters, the smallest DINOv3, weights from Hugging Face, gated)
  shared by the cameras, a small trained head per camera that keeps the patch grid, then an MLP; about 1 M
  trained parameters. `--encoder cnn` uses one small CNN per camera instead. The encoder adds about 35 ms per
  step for 256 copies × 3 cameras at 128 × 96 on the GPU.
- Learns the teacher's actions in its own rollouts (DAgger).
- `export/` holds `student_jit.pt` and `policy.json`, which is everything `deploy` needs.

## 5. Deploy on the real robot

Before each run:
- the follower servers are running;
- the scene is reset: the plug in its start port, the hub where the recording started it;
- someone is at the e-stop.

```sh
.venv-lerobot/bin/python -m grind.live.deploy runs/live/policies/plug_usb/student/export \
    --scene runs/live/scenes/plug_usb/scene.json --out runs/live/deploy [--dry-run]
```

How a run goes:
- **Start.** The arms move slowly to the start pose (planned and checked). The policy then runs at 30 Hz for the training episode's length.
- **Checks on every target before it is sent:**
  - joint limits;
  - links above the table;
  - arms apart;
  - fingertips at least 4 mm above the table.
- **Stops.** The run stops and holds position if an arm lags its target by more than 0.25 rad or a joint torque passes its limit.
- **Dry run.** `--dry-run` runs the cameras and the policy without moving after the start pose.
- **Logs.** States, actions, commands and torques at 30 Hz, and images at 4 Hz, go to `runs/live/deploy/<time>/`.

## 6. Close the loop

A failed real run shows where the simulation is wrong. Update the scene and train again from the last
checkpoint (`train --resume`), for example:
- the hub's pose: `snapshot` + `measure`;
- the gripper's real opening offset;
- the plug's retention force;
- the camera appearance.

## Tests

```sh
$GRIND_HARNESS_PYTHON -m pytest -q      # the Isaac Lab test runs when $GRIND_LAB_PYTHON and a built scene exist
```

The earlier offline pipeline (dataset video → Isaac Sim 6.1 scene, `grind.pipeline`) is still in the code. It is
not part of this workflow. Version history: `git tag -n`.
