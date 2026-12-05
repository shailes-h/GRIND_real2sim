# GRIND real2sim

Rebuild recorded robot episodes as physical simulation scenes: real mesh assets, the real robot model, and a
replay that reproduces what happened in the recording.

Source data: [RoboColosseum-25K](https://huggingface.co/datasets/RoboColosseum/RoboColosseum-25K) (fixed top camera,
two wrist cameras, joint trajectories). Reconstruction follows
[Real2Worlds2Real](https://github.com/real2worlds2real/real2worlds2real) wherever its tools accept this input.

The repository grows one tested step at a time. Each version below is tagged.

| Version | Adds | Check |
|---|---|---|
| v0.1 | Episode extraction from the dataset into per-episode folders | `pytest` |
| v0.2 | Host environment for the Real2Worlds2Real harness: Python 3.12 venv and Blender 4.5 LTS | `setup/harness.sh`, `pytest` |
| v0.3 | Simulator runtime for the harness checks: PhysX on Isaac Sim 5.1 / Isaac Lab 2.3, review renders on Isaac Sim 6 through a launcher stand-in | `setup/isaac.sh`, `pytest` |
| v0.4 | Bimanual YAM robot model: simulation URDF built from the vendor files, forward kinematics, posed meshes | `pytest` |
| v0.5 | Camera calibration from the robot's own outline: top camera pose, focal and arm spacing; wrist camera mounts | `pytest`; held-out outline error 1.4-2 px (top camera) |
| v0.6 | Metric scene layout: table plane, each object's size and pose at the first and last frame, fitted through the calibrated camera; object models as Blender sources under `scenes/` | `pytest`; object outlines within 0.5-1.2 px at the first frame |
| v0.7 | Robot replay in Isaac Sim 6: both arms at the calibrated spacing follow the recorded motion; renders from the calibrated cameras | `pytest`; TCP within 0.03 mm rms of the recording, simulated outline within 0.15 px of the calibrated model |
| v0.8 | Environments: table, floor, walls, nearby furniture and lights for each episode, built in Blender from the calibrated views and exported to USD; table and floor carry textures taken from the recording | `pytest`; table outline within 0.3 px of the top camera view (000826) |
| v0.9 | Wrist camera refinement against static scene objects, with a held-out acceptance test; a correction is kept only when views are spread at least 20° and held-out outlines improve | `pytest`; 004248 left accepted (held-out object outline 9.6 → 2.1 px), other three cameras keep the finger calibration |
| v0.10 | Full scene replay: objects and environment loaded with the robot, torque limits taken from the recorded controller effort, finger colliders from the finger mesh, per-episode corrections in `scenes/<robot>/<episode>/replay.json`, and scoring of object motion against the recording | `pytest`; 000826 grasps, carries and drops the tin into the pot (lift 170 mm vs 172 mm real); pot knock not reproduced; 004248 fails at the release |
| v0.11 | Arm model test (joint offsets and gravity sag fitted against head and wrist evidence, held-out acceptance) and an object recheck that refits one object's pose, scale and height from head and wrist views | `pytest`; no arm model accepted on either episode (sag coefficients fit to about zero); 000826 pot found about 1.9 cm too short |
| v0.12 | Impedance replay: arm drives use the real controller gains about the recorded state with inverse-dynamics feed-forward (`--servo stiff` keeps the old servo); `--gui` opens the Isaac Sim window; 000826 panel moved behind the arm; link colours closer to the real arm | `pytest`; free-space TCP rms 0.013 / 0.044 mm (000826); clamp 50 N per finger re-measured; scene goals still limited by the pot collider wall and the screwdriver handle width |

## Layout

| Path | Content |
|---|---|
| `grind/` | The Python package |
| `scenes/` | Per-episode sources: object list and the agent-written Blender model of each object |
| `tests/` | Tests; those that need the dataset are skipped without it |
| `third_party/` | Upstream code as git submodules, kept at upstream commits |
| `patches/` | Local changes to submodules, applied in the working tree only |
| `data/`, `episodes/`, `runs/` | Dataset copy, extracted episodes and outputs (not committed) |

## Setup

```sh
git clone --recurse-submodules <this repository>
git -C third_party/sam-3d-objects apply ../../patches/sam-3d-objects.patch
pip install -e . pytest
setup/harness.sh            # harness venv and Blender; writes env.local.sh
GRIND_ISAACSIM6_PYTHON=/path/to/isaacsim6/bin/python setup/isaac.sh   # Isaac Sim 5.1 + Isaac Lab 2.3 for physics checks
source env.local.sh
```

Place the dataset under `data/RoboColosseum-25K`, then:

```sh
python -m grind.data.extract bimanual-yam/000826 bimanual-yam/004248
pytest
```
