"""The plug_usb Isaac Lab scene loads, stays stable, and starts with the plug seated (needs $GRIND_LAB_PYTHON and a
built scene: `python -m grind.tasks.plug_usb.build`)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

SCENE = Path("runs/live/scenes/plug_usb/scene.json")
LAB = os.environ.get("GRIND_LAB_PYTHON")


@pytest.mark.skipif(not LAB or not SCENE.exists(), reason="needs Isaac Lab ($GRIND_LAB_PYTHON) and a built plug_usb scene")
def test_replay_start_is_stable_with_the_plug_seated(tmp_path):
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    subprocess.run([LAB, "-m", "grind.rl.replay", "plug_usb", str(SCENE), "--out", str(tmp_path), "--end", "3",
                    "--num-envs", "4"], check=True, env=env, capture_output=True, timeout=900)
    frames = json.loads((tmp_path / "replay.json").read_text())["frames"]
    assert not any(f["milestones"]["plug_out"] or f["success_now"] for f in frames)   # seated in its start port
    hub = [f["workpiece"] for f in frames]
    assert max(abs(a - b) for a, b in zip(hub[0], hub[-1])) < 0.002          # the hub rests where it was put


STATES = Path("runs/live/scenes/plug_usb/replay/states.npz")


@pytest.mark.skipif(not LAB or not STATES.exists(), reason="needs Isaac Lab and a ground-truth replay's states.npz")
def test_success_rule_on_built_states():
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    run = subprocess.run([LAB, "-m", "grind.tasks.plug_usb.check_success", str(SCENE), "--states", str(STATES)],
                         env=env, capture_output=True, text=True, timeout=900)
    rows = [json.loads(line) for line in run.stdout.splitlines() if line.startswith("{")]
    assert len(rows) == 7 and all(r["ok"] for r in rows), rows
    assert run.returncode == 0


@pytest.mark.skipif(not LAB, reason="needs Isaac Lab's Python ($GRIND_LAB_PYTHON) for torch")
def test_reward_levels_have_no_traps():
    """Phase order, grasp, every step toward the goal and every sub-goal's step (grind.tasks.plug_usb.check_reward)."""
    run = subprocess.run([LAB, "-m", "grind.tasks.plug_usb.check_reward"], capture_output=True, text=True, timeout=300,
                         cwd=Path(__file__).resolve().parents[1])
    assert run.returncode == 0, run.stdout + run.stderr
