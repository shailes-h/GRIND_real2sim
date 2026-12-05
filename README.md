# GRIND real2sim

Turns a recorded robot episode (top + two wrist videos, joint trajectory) into a physics scene in Isaac Sim that
replays it. Input: a [RoboColosseum-25K](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K) bimanual YAM
episode. Output: a real-vs-sim side-by-side video and a scene you can open and inspect.

## Requirements

- Linux, NVIDIA GPU (tested: 1× RTX 5090, 60 GB RAM)
- Isaac Sim 6.1, Blender 4.5 (installed by `setup/`)
- A Python env with SAM 3 for masks, given as `GRIND_PERCEPTION_PYTHON`
- Hugging Face token with access to the dataset
- AI agent for object building: [Claude Code](https://claude.com/claude-code) installed and logged in
  (`claude login`, or `ANTHROPIC_API_KEY` set)
  - it writes each object's Blender model and its physics, checks it in simulation and retries until accepted
  - it runs unattended, so allow Bash/Read/Write for this folder in Claude Code's settings
  - another agent: `--agent "<command>"` (reads the prompt on stdin)

## Setup (once)

```sh
git clone --recurse-submodules git@github.com:shailes-h/GRIND_real2sim.git && cd GRIND_real2sim
git -C third_party/sam-3d-objects apply ../../patches/sam-3d-objects.patch
pip install -e . pytest
setup/harness.sh                                                   # writes env.local.sh
GRIND_ISAACSIM6_PYTHON=/path/to/isaacsim6/bin/python setup/isaac.sh
source env.local.sh
export GRIND_PERCEPTION_PYTHON=/path/to/sam3-env/bin/python
```

## Video → scene

**1. Get the episode** (~1 min)

```sh
python -m grind.data.extract bimanual-yam/000826                     # -> episodes/bimanual-yam/000826
```

**2. Build the scene** (~30–90 min; times for 1× RTX 5090)

```sh
python -m grind.pipeline run episodes/bimanual-yam/000826
```

| Stage | What it does | Time |
|---|---|---|
| calibrate | camera poses and robot placement from the robot's outline | ~6 min |
| objects | AI agents build each object model, best of several attempts kept | ~20–60 min |
| layout | places objects and table at metric scale | ~11 min (incl. masks) |
| replay | physics replay of the recorded motion, scored against the video | ~2 min |
| render + compare | path-traced cameras and side-by-side, only if the replay is accepted | ~15 min |

To go faster:
- `--attempts N`: builds per object (default 4); more = fewer failed rounds
- `--agents N`: agents at once (default 8)
- `--gpus 0,1,…` and `--memory-gb N`: use more GPUs / RAM
- `--jobs N` with several episodes: run them side by side
- `--render all`: render even a rejected replay

**3. Look at the result**

- Side by side: `runs/replay/000826/side_by_side_head_image.mp4` (also `_left_`, `_right_`)
- Interactive (opens the Isaac Sim window and replays in real time):

```sh
OMNI_KIT_ACCEPT_EULA=YES $GRIND_ISAACSIM6_PYTHON -m grind.sim.replay episodes/bimanual-yam/000826 \
    --out runs/replay/000826-gui --corrections scenes/bimanual-yam/000826/replay.json --gui
```

## Tests

```sh
$GRIND_HARNESS_PYTHON -m pytest -q
```

Version history: `git tag -n`.
