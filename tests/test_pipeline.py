"""Scheduling of the scene pipeline: step order, job and GPU limits, the GPU gate, render acceptance and the per-object runner (pure Python, fake commands)."""
import json
import sys
import threading
import time
from pathlib import Path

import pytest

from grind.pipeline import gate, objects, schedule, stages
from grind.pipeline.schedule import Step


def test_least_loaded_gpu_with_room():
    assert schedule.plan_gpu({"0": 0.5, "1": 0.25}, 0.5, 1.0) == "1"
    assert schedule.plan_gpu({"0": 0.5, "1": 0.25}, 1.0, 1.0) is None
    assert schedule.plan_gpu({"0": 0.75}, 0.25, 1.0) == "0"


class Probe:
    """Callables that record how many of them run at once."""

    def __init__(self):
        self.lock, self.now, self.peak, self.order = threading.Lock(), 0, 0, []

    def __call__(self, name, ok=True, seconds=0.05):
        def body():
            with self.lock:
                self.now += 1
                self.peak = max(self.peak, self.now)
                self.order.append(name)
            time.sleep(seconds)
            with self.lock:
                self.now -= 1
            return ok
        return body


def test_needs_are_respected_and_failures_skip_what_follows():
    probe = Probe()
    steps = [Step("a", probe("a")), Step("b", probe("b"), needs=("a",)), Step("bad", probe("bad", ok=False)),
             Step("after_bad", probe("after_bad"), needs=("bad",)), Step("c", probe("c"), needs=("b", "a"))]
    results = schedule.run(steps, jobs=4)
    assert probe.order.index("a") < probe.order.index("b") < probe.order.index("c")
    assert {n: r.status for n, r in results.items()} == dict(a="ok", b="ok", bad="failed", after_bad="skipped", c="ok")


def test_job_limit():
    probe = Probe()
    schedule.run([Step(str(i), probe(str(i))) for i in range(6)], jobs=2)
    assert probe.peak == 2


def test_gpu_shares_limit_what_runs_together():
    probe = Probe()
    renders = [Step(f"render{i}", probe(f"render{i}"), gpu=1.0) for i in range(3)]
    schedule.run(renders, jobs=8, gpus=["0"])
    assert probe.peak == 1                       # a whole-GPU step never shares the GPU
    probe = Probe()
    schedule.run([Step(f"render{i}", probe(f"render{i}"), gpu=1.0) for i in range(4)], jobs=8, gpus=["0", "1"])
    assert probe.peak == 2
    probe = Probe()
    schedule.run([Step(f"physics{i}", probe(f"physics{i}"), gpu=0.25) for i in range(8)], jobs=8, gpus=["0"])
    assert probe.peak == 4


def test_cpu_steps_pass_a_step_waiting_for_the_gpu():
    probe = Probe()
    steps = [Step("render0", probe("render0", seconds=0.3), gpu=1.0), Step("render1", probe("render1"), gpu=1.0),
             Step("cpu", probe("cpu"))]
    schedule.run(steps, jobs=3, gpus=["0"])
    assert probe.order.index("cpu") < probe.order.index("render1")


def test_commands_see_their_gpu_and_must_leave_their_outputs(tmp_path):
    seen = tmp_path / "seen.txt"
    write_gpu = [sys.executable, "-c", f"import os; open({str(seen)!r}, 'w').write(os.environ['CUDA_VISIBLE_DEVICES'])"]
    results = schedule.run([Step("gpu", write_gpu, gpu=0.5, outputs=(seen,), log=tmp_path / "gpu.log"),
                            Step("silent", [sys.executable, "-c", "pass"], outputs=(tmp_path / "never",)),
                            Step("crash", [sys.executable, "-c", "raise SystemExit(3)"])], jobs=3, gpus=["1"])
    assert results["gpu"].status == "ok" and results["gpu"].gpu == "1" and seen.read_text() == "1"
    assert results["silent"].status == "failed" and "missing" in results["silent"].detail
    assert results["crash"].status == "failed" and "3" in results["crash"].detail


def test_existing_outputs_are_not_redone_unless_forced(tmp_path):
    out = tmp_path / "done"
    out.write_text("")
    probe = Probe()
    assert schedule.run([Step("a", probe("a"), outputs=(out,))])["a"].status == schedule.DONE_BEFORE
    assert schedule.run([Step("a", probe("a"), outputs=(out,), force=True)])["a"].status == "ok"
    assert probe.order == ["a"]


def test_condition_skips_a_step():
    probe = Probe()
    results = schedule.run([Step("replay", probe("replay")), Step("render", probe("render"), needs=("replay",), when=lambda: False)])
    assert results["render"].status == "skipped" and probe.order == ["replay"]


def test_bad_graphs_are_refused():
    with pytest.raises(ValueError):
        schedule.run([Step("a", None, needs=("missing",))])
    with pytest.raises(ValueError):
        schedule.run([Step("a", None), Step("a", None)])
    with pytest.raises(ValueError):
        schedule.run([Step("a", None, gpu=2.0)])


def test_gate_hands_out_each_slot_once(tmp_path):
    held, peak, lock = [], [0], threading.Lock()

    def worker():
        with gate.slot(tmp_path, ["0", "1"], 1, poll_s=0.01) as gpu:
            with lock:
                held.append(gpu)
                peak[0] = max(peak[0], len(held))
            time.sleep(0.05)
            with lock:
                held.remove(gpu)

    threads = [threading.Thread(target=worker) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert peak[0] == 2 and not held


def write_replay(folder: Path, seconds=None, **object_score):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "tracking.json").write_text(json.dumps(dict(seconds=seconds)))
    score = dict(support_ok=True, at_rest=True) | object_score
    (folder / "scores.json").write_text(json.dumps(dict(objects=dict(tin=score))))
    return folder


def test_which_replays_are_rendered(tmp_path):
    assert stages.accepted(write_replay(tmp_path / "good"))
    assert stages.accepted(write_replay(tmp_path / "grasp", grasp=dict(lifted=True, carried=True)))
    assert not stages.accepted(write_replay(tmp_path / "dropped", grasp=dict(lifted=True, carried=False)))
    assert not stages.accepted(write_replay(tmp_path / "wrong_support", support_ok=False))
    assert not stages.accepted(write_replay(tmp_path / "short", seconds=5.0))
    assert not stages.accepted(tmp_path / "missing")


def test_episode_steps_chain_the_stages(tmp_path):
    episode = tmp_path / "episodes/bimanual-yam/000001"
    steps = {s.name: s for s in stages.episode_steps(episode)}
    assert list(steps) == [f"000001/{s}" for s in ("robot_masks", "head", "wrist", "object_masks", "objects", "layout", "replay", "render", "compare")]
    assert steps["000001/render"].needs == ("000001/replay",) and steps["000001/render"].gpu == 1.0
    assert steps["000001/render"].when is not None
    only = {s.name: s for s in stages.episode_steps(episode, ("replay", "render"), render="all")}
    assert list(only) == ["000001/replay", "000001/render", "000001/compare"] and only["000001/replay"].needs == ()
    assert only["000001/render"].when is None
    assert "000001/render" not in {s.name for s in stages.episode_steps(episode, render="none")}


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A repository root with one episode scene: tin built before (with a scale), cup only described."""
    monkeypatch.setattr(objects, "ROOT", tmp_path)
    scene = tmp_path / "scenes/bimanual-yam/000001"
    (scene / "objects/cup").mkdir(parents=True)
    (scene / "objects.json").write_text(json.dumps(dict(objects=[dict(name="tin", prompts=["tin"], run="runs/000001/tasks/old",
                                                                        attempt="attempt-002", scale_applied=1.1, scale_from="attempt-001")])))
    (scene / "objects/cup/build.json").write_text(json.dumps(dict(objective="a cup", references=["runs/000001/ref/cup.png"], prompts=["cup"])))
    old = tmp_path / "runs/000001/tasks/old"
    old.mkdir(parents=True)
    (old / "run.json").write_text(json.dumps(dict(objective="a tin", asset_contract=dict(kind="rigid", front_axis="+Y"))))
    (old / "input_manifest.json").write_text(json.dumps(dict(inputs=[dict(source=str(tmp_path / "runs/000001/ref/tin.png"))])))
    return scene


def test_objects_to_build(repo):
    assert [s.name for s in objects.build_specs(repo, None, force=False)] == ["cup"]
    specs = {s.name: s for s in objects.build_specs(repo, None, force=True)}
    assert specs["tin"].objective == "a tin" and specs["tin"].references == ("runs/000001/ref/tin.png",)
    assert specs["tin"].front_axis == "+Y" and specs["cup"].prompts == ("cup",)


FAKE_HARNESS = """import json, pathlib, sys, uuid
runs = pathlib.Path(sys.argv[sys.argv.index("--runs") + 1])
task = runs / ("run-" + sys.argv[sys.argv.index("--objective") + 1].replace(" ", "-") + "-" + uuid.uuid4().hex[:6])
task.mkdir(parents=True)
(task / "run.json").write_text(json.dumps(dict(status="started")))
print("log line"); print(json.dumps(dict(ok=True, task=str(task))))
"""
FAKE_AGENT = """import json, pathlib, re, sys, time
task = pathlib.Path(re.search(r"task (runs/\\S+) ", sys.stdin.read()).group(1))
time.sleep(0.2)
if "tin" in str(task):
    sys.exit(1)        # gives up
bundle = task / "attempts/attempt-003/simulator-001"
bundle.mkdir(parents=True)
(bundle / "rigid_validation.json").write_text(json.dumps(dict(ok=True)))
(task / "attempts/attempt-003/agent_scene.py").write_text("# cup model " + task.name)
(task / "run.json").write_text(json.dumps(dict(status="accepted", accepted_attempt="attempt-003")))
"""


def test_candidates_rank_accepted_then_validated_then_fit():
    ranked = sorted([dict(attempt=None), dict(attempt="a", validated=False, fit=dict(iou=0.99, outline_mean_px=0.1)),
                     dict(attempt="b", validated=True, fit=dict(iou=0.90, outline_mean_px=1.0)),
                     dict(attempt="c", validated=True, fit=dict(iou=0.95, outline_mean_px=0.8)),
                     dict(attempt="d", validated=True, fit=None)], key=objects.rank_key, reverse=True)
    assert [c["attempt"] for c in ranked] == ["c", "b", "d", "a", None]


def test_parallel_attempts_per_object_and_the_best_is_recorded(repo, tmp_path, monkeypatch):
    (tmp_path / "harness.py").write_text(FAKE_HARNESS)
    (tmp_path / "agent.py").write_text(FAKE_AGENT)
    monkeypatch.setenv("GRIND_HARNESS", "harness")
    monkeypatch.setenv("GRIND_BLENDER", "blender")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(objects, "init_command", lambda spec, tasks, harness, blender:
                        [sys.executable, str(tmp_path / "harness.py"), "--runs", str(tasks), "--objective", spec.objective])
    fits = iter([0.5, 0.9, 0.7])            # the second cup candidate to be scored fits best
    monkeypatch.setattr(objects, "fit_candidate", lambda episode, spec, c, env: dict(iou=next(fits), outline_mean_px=1.0))
    started = time.time()
    code = objects.main([str(tmp_path / "episodes/bimanual-yam/000001"), "--force", "--attempts", "3", "--agents", "6",
                         "--agent", f"{sys.executable} {tmp_path / 'agent.py'}"])
    assert time.time() - started < 6 * 0.2 + 1.0                # the six agents ran side by side
    assert code == 1                                            # every tin attempt gave up
    listing = {o["name"]: o for o in json.loads((repo / "objects.json").read_text())["objects"]}
    assert listing["tin"]["run"] == "runs/000001/tasks/old" and listing["tin"]["scale_applied"] == 1.1     # untouched
    (record,) = (tmp_path / "runs/000001/tasks").glob("cup-candidates-*.json")
    record = json.loads(record.read_text())
    assert len(record["candidates"]) == 3 and record["chosen"]["fit"]["iou"] == 0.9
    assert listing["cup"] == dict(name="cup", prompts=["cup"], run=record["chosen"]["task"], attempt="attempt-003")
    assert (repo / "objects/cup/object.py").read_text() == "# cup model " + Path(record["chosen"]["task"]).name
    (tin,) = (tmp_path / "runs/000001/tasks").glob("tin-candidates-*.json")
    assert json.loads(tin.read_text())["chosen"] is None
    assert len(list((tmp_path / "runs/pipeline/objects/000001").glob("tin.*.log"))) == 3


def test_memory_budget_and_exclusive_groups():
    probe = Probe()
    schedule.run([Step(f"big{i}", probe(f"big{i}"), memory_gb=16) for i in range(4)], jobs=8, memory_gb=40)
    assert probe.peak == 2
    probe = Probe()
    schedule.run([Step(f"isaac{i}", probe(f"isaac{i}"), memory_gb=1, exclusive="isaac") for i in range(3)], jobs=8)
    assert probe.peak == 1
    probe = Probe()          # little memory left on the machine: one at a time (never none)
    schedule.run([Step(f"s{i}", probe(f"s{i}"), memory_gb=8) for i in range(3)], jobs=8, free_gb=lambda: 10.0)
    assert probe.peak == 1
    with pytest.raises(ValueError):
        schedule.run([Step("huge", None, memory_gb=50)], memory_gb=40)


def test_gate_waits_for_free_memory(tmp_path):
    free = iter([2.0, 2.0, 30.0])
    started = time.time()
    with gate.slot(tmp_path, ["0"], 1, poll_s=0.05, free_gb=16, available=lambda: next(free)) as gpu:
        assert gpu == "0" and time.time() - started >= 0.1


def test_isaac_steps_go_through_the_gate_one_at_a_time(tmp_path):
    steps = {s.name: s for s in stages.episode_steps(tmp_path / "episodes/bimanual-yam/000001")}
    for name in ("000001/replay", "000001/render"):
        assert steps[name].exclusive == "isaac" and "grind.pipeline.gate" in steps[name].command
