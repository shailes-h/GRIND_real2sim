"""A short replay (the first two action chunks) in Isaac Sim follows the recording. Skipped until env.local.sh has been sourced (GRIND_ISAACSIM6_PYTHON)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
EPISODE = ROOT / "episodes/bimanual-yam/000826"
CALIBRATION = ROOT / "runs/calib/bimanual-yam-000826/head.json"
pytestmark = pytest.mark.skipif(
    not os.environ.get("GRIND_ISAACSIM6_PYTHON") or not EPISODE.exists() or not CALIBRATION.exists(),
    reason="needs Isaac Sim 6 (source env.local.sh), the extracted episode and its head calibration")


def replay(*arguments):
    return subprocess.run([os.environ["GRIND_ISAACSIM6_PYTHON"], "-m", "grind.sim.replay", *arguments], cwd=ROOT,
                          env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"), capture_output=True)


def test_first_seconds_follow_the_recording(tmp_path):
    run = replay(str(EPISODE), "--out", str(tmp_path), "--seconds", "5", "--no-render", "--robot-only")
    assert run.returncode == 0, run.stdout.decode()[-3000:]
    report = json.loads((tmp_path / "tracking.json").read_text())
    assert report["frames"] >= 30 and not report["rendered"]
    for arm in ("left", "right"):
        assert report[arm]["tcp_mm"]["max"] < 0.3 and report[arm]["tcp_mm"]["rms"] < 0.05
        assert report[arm]["finger_free_mm"]["max"] < 0.1 and report[arm]["finger_mirror_mm"]["max"] < 0.01
        assert max(report[arm][f"joint{i}_deg"]["max"] for i in range(1, 7)) < 0.05


def test_a_failing_replay_exits_non_zero(tmp_path):
    assert replay(str(tmp_path / "no_such_episode"), "--out", str(tmp_path)).returncode != 0


def test_physics_only_by_default_then_render_from_the_recorded_poses(tmp_path):
    run = replay(str(EPISODE), "--out", str(tmp_path), "--seconds", "1", "--robot-only")
    assert run.returncode == 0, run.stdout.decode()[-3000:]
    assert not list(tmp_path.glob("*.mp4")) and not json.loads((tmp_path / "tracking.json").read_text())["rendered"]
    run = subprocess.run([os.environ["GRIND_ISAACSIM6_PYTHON"], "-m", "grind.sim.render", str(tmp_path), "--spp", "4"], cwd=ROOT,
                         env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"), capture_output=True)
    assert run.returncode == 0, run.stdout.decode()[-3000:]
    frames = json.loads((tmp_path / "tracking.json").read_text())["frames"]
    assert json.loads((tmp_path / "tracking.json").read_text())["rendered"]
    assert json.loads((tmp_path / "render.json").read_text())["frames"] == frames
    import av
    import numpy as np
    for camera in ("head_image", "left_image", "right_image"):
        images = [f.to_ndarray(format="rgb24") for f in av.open(str(tmp_path / f"{camera}.mp4")).decode(video=0)]
        assert len(images) == frames and all(image.mean() > 20 for image in images)      # none left black
    masks = np.load(tmp_path / "head_mask.npz")
    assert len(masks["masks"]) == frames and np.unpackbits(masks["masks"], axis=1).sum(1).min() > 1000
