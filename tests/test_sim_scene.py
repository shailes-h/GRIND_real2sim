"""Objects at rest and a grasp in Isaac Sim: the start of episode 004248 up to the carried screwdriver (before the policy eases its grip at frame 280).
Skipped until env.local.sh has been sourced (GRIND_ISAACSIM6_PYTHON)."""
import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest

from grind.sim.control import FINGER_MAX_FORCE, FINGER_STIFFNESS

ROOT = Path(__file__).resolve().parents[1]
EPISODE = ROOT / "episodes/bimanual-yam/004248"
LAYOUT = ROOT / "runs/scenes/bimanual-yam-004248/layout.json"
CORRECTIONS = ROOT / "scenes/bimanual-yam/004248/replay.json"
pytestmark = pytest.mark.skipif(
    not os.environ.get("GRIND_ISAACSIM6_PYTHON") or not EPISODE.exists() or not LAYOUT.exists(),
    reason="needs Isaac Sim 6 (source env.local.sh), the extracted episode and its scene layout")


def test_objects_stay_put_until_touched_and_the_screwdriver_is_clamped_and_carried(tmp_path):
    run = subprocess.run([os.environ["GRIND_ISAACSIM6_PYTHON"], "-m", "grind.sim.replay", str(EPISODE), "--out", str(tmp_path),
                          "--corrections", str(CORRECTIONS), "--seconds", "25", "--no-render"], cwd=ROOT,
                         env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"), capture_output=True)
    assert run.returncode == 0, run.stdout.decode()[-3000:]
    scores = json.loads((tmp_path / "scores.json").read_text())["objects"]
    replay = np.load(tmp_path / "replay.npz")
    steps = replay["frame_step"]
    travel = 1000 * np.linalg.norm(replay["object_poses"][steps, :, :3, 3] - replay["object_poses"][steps[0], :, :3, 3], axis=2)
    for i, name in enumerate(replay["objects"]):
        assert scores[name]["settle_mm"] < 0.3 and scores[name]["settle_deg"] < 0.5
        assert travel[:200, i].max() < 0.1                       # nothing touches them for the first 200 frames

    grasp = scores["screwdriver"]["grasp"]
    assert grasp["arm"] == "left" and grasp["carried"] and grasp["lifted"]
    # while it squeezes, the finger stalls on the handle so far from its target that the drive is at its force limit
    held = np.flatnonzero(replay["blocked"][:, 0])
    finger = replay["dof_names"].tolist().index("left_joint7")
    short = replay["q"][steps[held], finger] - replay["q_target"][steps[held], replay["joints"].tolist().index("left_joint7")]
    assert len(held) > 20 and (FINGER_STIFFNESS * short[5:] > FINGER_MAX_FORCE).all()
