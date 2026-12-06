"""The task-agnostic RL pieces: kinematics, retargeting, curricula (grind.rl.check_core, in Isaac Lab's Python for
torch) and the stage runner (grind.rl.loop, here)."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

LAB = os.environ.get("GRIND_LAB_PYTHON")
ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(not LAB, reason="needs Isaac Lab's Python ($GRIND_LAB_PYTHON) for torch")
def test_kinematics_retargeting_and_curricula():
    run = subprocess.run([LAB, "-m", "grind.rl.check_core"], capture_output=True, text=True, timeout=300, cwd=ROOT,
                         env=dict(os.environ, PYTHONPATH=str(ROOT)))
    assert run.returncode == 0, run.stdout + run.stderr


def test_loop_runs_stages_in_order_times_them_and_stops_at_a_failed_gate(tmp_path, monkeypatch):
    from grind.rl import loop
    monkeypatch.setenv("GRIND_HARNESS_PYTHON", sys.executable)
    run = tmp_path / "run"
    stages = [
        loop.Stage("make", "writes a number", "harness", ["-c", "import json; open('{run}/n.json','w').write(json.dumps({{'n': 3}}))"],
                   outputs=["{run}/n.json"], gate=loop.json_gate("{run}/n.json", lambda d: d["n"] == 3, ("n",))),
        loop.Stage("judge", "fails its gate", "harness", ["-c", "pass"],
                   gate=loop.json_gate("{run}/n.json", lambda d: d["n"] > 5, ("n",))),
        loop.Stage("never", "must not run", "harness", ["-c", "open('{run}/ran','w')"]),
    ]
    r = loop.Run("fake", run, {})
    run.mkdir()
    assert r.execute(stages[0]) and not r.execute(stages[1])
    status = json.loads((run / "status.json").read_text())
    assert status["stages"]["make"]["state"] == "done" and status["stages"]["make"]["numbers"] == {"n": 3}
    assert status["stages"]["judge"]["verdict"] == "gate failed" and status["stages"]["judge"]["seconds"] >= 0
    assert "| make |" in (run / "timeline.md").read_text()
    events = [json.loads(line) for line in (run / "events.jsonl").read_text().splitlines()]
    assert [e["state"] for e in events] == ["started", "done", "started", "failed"]
    assert not (run / "ran").exists()


def test_live_metrics_reads_the_last_training_iteration(tmp_path):
    from grind.rl.loop import live_metrics
    log = tmp_path / "train.log"
    log.write_text("Learning iteration 4/10\n  Mean episode task_success: 0.25\n"
                   "Learning iteration 5/10\n  Mean episode task_success: 0.5\n  Mean episode dr_scale: 0.4000\n  ETA: 0:01:02\n")
    assert live_metrics(log) == dict(iteration=5, of=10, task_success=0.5, dr_scale=0.4, eta="0:01:02")


def test_audit_judge_tells_transients_from_traps():
    """The reward audit: short contact transients and a shallow detour pass; a lasting fall of a phase fails; success
    must hold once, from false at the start to true at the end."""
    import numpy as np

    from grind.rl.audit import judge
    fps = 30
    level = np.concatenate([np.linspace(0, 4, 300), np.full(300, 2.8), np.linspace(4, 12, 300), np.full(300, 16.0)])
    level[700:712] -= 3.0                                   # 0.4 s off the port's rim
    now = np.zeros(len(level), bool)
    now[1000:] = True
    r = judge(level, now, fps, 15)
    assert r["ok"] and r["dips"], r                         # the 1.2-level detour is listed for QA, and passes
    trap = level.copy()
    trap[650:760] -= 3.0                                    # 3.7 s a phase lower
    assert not judge(trap, now, fps, 15)["checks"]["rises"]
    flicker = now.copy()
    flicker[1100:1105] = False
    assert not judge(level, flicker, fps, 15)["checks"]["success"]
