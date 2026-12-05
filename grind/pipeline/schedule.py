"""Run a graph of steps concurrently: a limit on steps at once and a share of a GPU per step.

Pure Python.  A step is a command line (or a Python callable) with the steps it needs, the share of one GPU it
occupies while it runs (0 for CPU work, 1 for a whole-GPU render) and the files that must exist afterwards.  Steps
are started in the order they were given as soon as what they need has succeeded, a slot is free and some GPU has
room for their share; a GPU step sees only its GPU (CUDA_VISIBLE_DEVICES).  A step whose output files already
exist is not run again (unless forced); a step after a failed or skipped one is skipped.
"""
from __future__ import annotations

import os
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Sequence

OK, FAILED, SKIPPED, DONE_BEFORE = "ok", "failed", "skipped", "done before"


@dataclass
class Step:
    name: str                                   # unique, e.g. "000826/replay"
    command: Sequence[str] | Callable[[], bool | tuple[bool, str]] | None = None   # argv, or a callable: success [, detail]
    needs: tuple[str, ...] = ()
    gpu: float = 0.0                            # share of one GPU while running
    outputs: tuple[Path, ...] = ()              # must exist afterwards; all present beforehand: not run again
    log: Path | None = None                     # stdout and stderr of a command
    env: dict[str, str] = field(default_factory=dict)
    cwd: Path | None = None
    when: Callable[[], bool] | None = None      # checked once `needs` succeeded: False skips the step
    force: bool = False
    memory_gb: float = 1.0                      # RAM it may take at its peak
    exclusive: str | None = None                # steps of the same group never run together (e.g. "isaac")


@dataclass
class Result:
    status: str
    seconds: float = 0.0
    gpu: str | None = None
    detail: str = ""


def plan_gpu(load: dict[str, float], share: float, capacity: float) -> str | None:
    """The GPU with room for `share` (the least loaded one), or None."""
    fits = [g for g in load if load[g] + share <= capacity + 1e-9]
    return min(fits, key=lambda g: (load[g], list(load).index(g))) if fits else None


def available_gb() -> float:
    """MemAvailable of the machine (inf where /proc/meminfo is missing)."""
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return float("inf")


def _execute(step: Step, gpu: str | None) -> tuple[bool, str]:
    if callable(step.command):
        outcome = step.command()
        return (bool(outcome[0]), str(outcome[1])) if isinstance(outcome, tuple) else (bool(outcome), "")
    env = dict(os.environ, **step.env)
    if gpu is not None:
        env["CUDA_VISIBLE_DEVICES"] = gpu
    if step.log:
        step.log.parent.mkdir(parents=True, exist_ok=True)
    with open(step.log, "w") if step.log else open(os.devnull, "w") as log:
        code = subprocess.run(list(step.command), stdout=log, stderr=subprocess.STDOUT, env=env, cwd=step.cwd).returncode
    missing = [str(p) for p in step.outputs if not Path(p).exists()]
    if code != 0:
        return False, f"exit code {code}"
    if missing:
        return False, "missing " + ", ".join(missing)
    return True, ""


def run(steps: list[Step], jobs: int = 1, gpus: Sequence[str] = ("0",), gpu_capacity: float = 1.0,
        on_change: Callable[[str, Result], None] | None = None, poll_s: float = 0.05, memory_gb: float = float("inf"),
        free_gb: Callable[[], float] = available_gb, reserve_gb: float = 4.0) -> dict[str, Result]:
    """Run `steps`; returns name -> Result.  `on_change` is called (from this thread) when a step ends.

    Memory: the `memory_gb` of the running steps stays within `memory_gb`, and a step only starts while the machine
    has its `memory_gb` plus `reserve_gb` available (`free_gb`) - a step always starts when nothing else runs."""
    names = [s.name for s in steps]
    if len(set(names)) != len(names):
        raise ValueError("step names must be unique")
    known = set(names)
    for s in steps:
        if set(s.needs) - known:
            raise ValueError(f"{s.name} needs unknown steps {sorted(set(s.needs) - known)}")
        if s.gpu > gpu_capacity:
            raise ValueError(f"{s.name} needs more of a GPU than one has")
        if s.memory_gb > memory_gb:
            raise ValueError(f"{s.name} needs more memory than the budget")
        if s.gpu > 0 and not gpus:
            raise ValueError(f"{s.name} needs a GPU and none was given")
    results: dict[str, Result] = {}
    pending = list(steps)
    running: dict[str, tuple[threading.Thread, list, str | None, float]] = {}
    load = {str(g): 0.0 for g in gpus}

    def finish(name: str, result: Result):
        results[name] = result
        if on_change:
            on_change(name, result)

    while pending or running:
        for name, (thread, box, gpu, started) in list(running.items()):
            if not thread.is_alive():
                del running[name]
                step = next(s for s in steps if s.name == name)
                if gpu is not None:
                    load[gpu] -= step.gpu
                ok, detail = box[0] if box else (False, "crashed")
                finish(name, Result(OK if ok else FAILED, round(time.time() - started, 1), gpu, detail))
        progressed = False
        for step in list(pending):
            states = [results[n].status if n in results else None for n in step.needs]
            if any(s in (FAILED, SKIPPED) for s in states):
                pending.remove(step)
                finish(step.name, Result(SKIPPED, detail="a needed step did not succeed"))
                progressed = True
                continue
            if not all(s in (OK, DONE_BEFORE) for s in states):
                continue
            if step.when is not None and not step.when():
                pending.remove(step)
                finish(step.name, Result(SKIPPED, detail="condition not met"))
                progressed = True
                continue
            if step.outputs and not step.force and all(Path(p).exists() for p in step.outputs):
                pending.remove(step)
                finish(step.name, Result(DONE_BEFORE))
                progressed = True
                continue
            if len(running) >= jobs:
                break
            held = [next(s for s in steps if s.name == n) for n in running]
            if step.exclusive and any(s.exclusive == step.exclusive for s in held):
                continue
            if running and (sum(s.memory_gb for s in held) + step.memory_gb > memory_gb
                            or free_gb() < step.memory_gb + reserve_gb):
                continue
            gpu = plan_gpu(load, step.gpu, gpu_capacity) if step.gpu > 0 else None
            if step.gpu > 0 and gpu is None:
                continue            # a later CPU step may still start
            if gpu is not None:
                load[gpu] += step.gpu
            box: list = []
            thread = threading.Thread(target=lambda s=step, g=gpu, b=box: b.append(_guarded(s, g)), daemon=True)
            running[step.name] = (thread, box, gpu, time.time())
            pending.remove(step)
            thread.start()
            progressed = True
        if not progressed:
            time.sleep(poll_s)
    return results


def _guarded(step: Step, gpu: str | None) -> tuple[bool, str]:
    try:
        return _execute(step, gpu)
    except Exception as error:      # a step that cannot even start has failed; the others go on
        return False, repr(error)
