"""The real2sim loop as one command: a task's stages, from the data on disk to a trained and evaluated teacher, each
timed and gated.

    $GRIND_HARNESS_PYTHON -m grind.rl.loop plug_usb --run runs/loop/plug_usb/<id> [--from STAGE] [--to STAGE]
    $GRIND_HARNESS_PYTHON -m grind.rl.loop plug_usb --run runs/loop/plug_usb/<id> --status     # where it is
    ... --add train '--max-hours 7'          # extra arguments for one stage (a budget, a knob the trainer may turn)

The task lists its stages in `grind.tasks.<task>.stages.STAGES`, its inputs in `INPUTS` and, in `RESOLVE`, values
that earlier stages decide (e.g. the checkpoint training ended with).  A stage is a command
(run in the harness or the Isaac Lab Python), the files it must leave, and a gate that reads them.  The runner
  - runs the stages in order, each one's output to `<run>/logs/<stage>.log`;
  - after each, checks that its files exist and its gate passes, and stops at the first that fails (fix the cause,
    then `--from <stage>`);
  - keeps `<run>/status.json` (per stage: start, end, seconds, gate verdict and numbers; while training: its
    iteration, ETA and success rates) and `<run>/timeline.md`, and appends every start, end and failure to
    `<run>/events.jsonl` (what a monitor or a person watches).
One Isaac process runs at a time (the GPU is shared by nothing else).
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable


@dataclass
class Stage:
    name: str
    what: str                                  # one line: what it does
    python: str                                # "harness" or "lab"
    args: list[str]                            # module and arguments; {run} and the task's INPUTS are filled in
    outputs: list[str] = field(default_factory=list)
    gate: Callable[[Callable[[str], Path]], tuple[bool, dict]] | None = None   # (path of a {template}) -> ok, numbers
    timeout_h: float = 12.0


PYTHONS = dict(harness="GRIND_HARNESS_PYTHON", lab="GRIND_LAB_PYTHON")


def json_gate(path: str, check: Callable[[dict], bool], keys: tuple[str, ...] = ()):
    """A gate that reads one json output: ok when `check(data)`, reporting `keys` of it."""
    def gate(p):
        data = json.loads(p(path).read_text())
        return bool(check(data)), {k: data.get(k) for k in keys}
    return gate


class Run:
    def __init__(self, task: str, run: Path, inputs: dict, resolve: dict | None = None):
        self.task, self.run, self.resolve = task, run, resolve or {}
        self.fill = dict(run=str(run), task=task, **{k: str(v) for k, v in inputs.items()})
        self.status_path = run / "status.json"
        self.status = json.loads(self.status_path.read_text()) if self.status_path.exists() else \
            dict(task=task, run=str(run), stages={}, created=time.time())

    def path(self, template: str) -> Path:
        return Path(template.format(**self.fill))

    def event(self, **e):
        e["t"] = time.time()
        with open(self.run / "events.jsonl", "a") as f:
            f.write(json.dumps(e) + "\n")

    def save(self):
        self.status["updated"] = time.time()
        self.status_path.write_text(json.dumps(self.status, indent=1))
        rows = ["| stage | what | seconds | verdict |", "|---|---|---|---|"]
        total = 0.0
        for name, s in self.status["stages"].items():
            sec = s.get("seconds")
            total += sec or 0.0
            rows.append(f"| {name} | {s.get('what', '')} | {'' if sec is None else f'{sec:.0f}'} | {s.get('verdict', s.get('state', ''))} |")
        rows.append(f"| **total** | | **{total:.0f}** ({total / 3600:.2f} h) | |")
        (self.run / "timeline.md").write_text(f"# {self.task}: {self.run}\n\n" + "\n".join(rows) + "\n")

    def execute(self, stage: Stage) -> bool:
        exe = os.environ.get(PYTHONS[stage.python])
        assert exe, f"${PYTHONS[stage.python]} is not set: source env.local.sh"
        for key, how in self.resolve.items():      # values known only once earlier stages ran
            if any("{" + key + "}" in a for a in stage.args):
                self.fill[key] = str(how(self.path))
        args = [a.format(**self.fill) for a in stage.args]
        log = self.run / "logs" / f"{stage.name}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        rec = self.status["stages"][stage.name] = dict(what=stage.what, state="running", start=time.time(),
                                                        command=" ".join([PYTHONS[stage.python]] + args), log=str(log))
        self.save()
        self.event(stage=stage.name, state="started")
        env = dict(os.environ, PYTHONPATH=str(Path.cwd()) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        with open(log, "w") as out:
            proc = subprocess.Popen([exe] + args, stdout=out, stderr=subprocess.STDOUT, env=env)
            deadline = time.time() + stage.timeout_h * 3600
            while proc.poll() is None:
                time.sleep(15)
                rec["live"] = live_metrics(log)
                self.save()
                if time.time() > deadline:
                    proc.kill()
        rec.update(end=time.time(), seconds=round(time.time() - rec["start"], 1), exit=proc.returncode,
                   live=live_metrics(log))
        missing = [o for o in stage.outputs if not self.path(o).exists()]
        ok, numbers = proc.returncode == 0 and not missing, {}
        if ok and stage.gate is not None:
            try:
                ok, numbers = stage.gate(self.path)
            except Exception as e:             # a gate that cannot read its output fails the stage
                ok, numbers = False, dict(gate_error=repr(e))
        rec.update(state="done" if ok else "failed", numbers=numbers,
                   verdict="pass" if ok else (f"exit {proc.returncode}" if proc.returncode else
                                              f"missing {missing}" if missing else "gate failed"))
        self.save()
        self.event(stage=stage.name, state=rec["state"], verdict=rec["verdict"], seconds=rec["seconds"], numbers=numbers)
        return ok


ITERATION = re.compile(r"Learning iteration (\d+)/(\d+)")
METRIC = re.compile(r"Mean episode (\w+): (-?[\d.]+|nan)")
ETA = re.compile(r"ETA: ([\d:]+)")


def live_metrics(log: Path) -> dict:
    """The last training iteration's numbers in an rsl_rl log (empty for other stages)."""
    try:
        with open(log, "rb") as f:
            f.seek(max(0, f.seek(0, 2) - 20000))
            tail = f.read().decode(errors="replace")
    except FileNotFoundError:
        return {}
    its = ITERATION.findall(tail)
    if not its:
        return {}
    last = tail[tail.rfind("Learning iteration"):]
    out = dict(iteration=int(its[-1][0]), of=int(its[-1][1]))
    out.update({k: float(v) for k, v in METRIC.findall(last)
                if k in ("task_success", "drill_success", "dr_scale", "drill_frontier_from_s", "succeeded", "prior_weight")})
    eta = ETA.findall(last)
    if eta:
        out["eta"] = eta[-1]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task")
    ap.add_argument("--run", type=Path, required=True, help="folder for everything this run makes")
    ap.add_argument("--from", dest="first", help="start at this stage (earlier ones must have passed)")
    ap.add_argument("--to", dest="last", help="stop after this stage")
    ap.add_argument("--status", action="store_true", help="print where the run is and exit")
    ap.add_argument("--add", nargs=2, action="append", default=[], metavar=("STAGE", "ARGS"),
                    help="append arguments to a stage's command, e.g. --add train '--max-hours 7' (recorded in status.json)")
    args = ap.parse_args()
    spec = importlib.import_module(f"grind.tasks.{args.task}.stages")
    args.run.mkdir(parents=True, exist_ok=True)
    run = Run(args.task, args.run, spec.INPUTS, getattr(spec, "RESOLVE", None))
    names = [s.name for s in spec.STAGES]
    for name, extra in args.add:
        assert name in names, f"no stage {name}: {names}"
        stage = spec.STAGES[names.index(name)]
        stage.args = [*stage.args, *shlex.split(extra)]
    if args.status:
        for name in names:
            s = run.status["stages"].get(name, {})
            print(f"{name:14s} {s.get('state', '-'):8s} {s.get('seconds', '')!s:>8s}  {s.get('verdict', '')}  {s.get('live') or s.get('numbers') or ''}")
        return
    first = names.index(args.first) if args.first else 0
    last = names.index(args.last) if args.last else len(names) - 1
    for name in names[:first]:
        assert run.status["stages"].get(name, {}).get("state") == "done", f"stage {name} has not passed: run it first"
    run.event(state="run started", stages=names[first:last + 1])
    for stage in spec.STAGES[first:last + 1]:
        print(f"[{time.strftime('%H:%M:%S')}] {stage.name}: {stage.what}", flush=True)
        if not run.execute(stage):
            rec = run.status["stages"][stage.name]
            print(f"  FAILED ({rec['verdict']}, {rec['seconds']:.0f} s): see {rec['log']}", flush=True)
            sys.exit(1)
        rec = run.status["stages"][stage.name]
        print(f"  passed in {rec['seconds']:.0f} s {rec.get('numbers') or ''}", flush=True)
    run.event(state="run finished")


if __name__ == "__main__":
    main()
