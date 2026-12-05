"""Build the object models of an episode's scene in parallel: one Real2Worlds2Real task and one coding agent per object.

    python -m grind.pipeline.objects episodes/bimanual-yam/004248 [--objects tray screwdriver] [--agents 3] [--force]

What to build comes from scenes/<robot>/<episode>/objects/<name>/build.json (tracked):

    {"objective": "...",                    # the harness objective: what the object is, which views show it, how it is used
     "references": ["runs/004248/ref/tray/head_000.png", ...],    # images, relative to the repository
     "prompts": ["black tray"],             # SAM 3 prompts (for a new objects.json entry)
     "asset_kind": "rigid", "front_axis": "+Y", "measurements": "runs/.../measurements.json"}    # optional

An object without build.json is rebuilt (with --force) from the objective and inputs of the harness run that
objects.json names for it.  Objects that objects.json already lists with a run are skipped unless --force.  The fit score needs the object masks
(`grind.scene.masks`, which only need the prompts); without them candidates are ranked on the harness checks.

Per object, --attempts independent builds run at once (default 4): each is its own harness task under
runs/<episode>/tasks/ (`real2sim-harness task init`) with its own agent (--agent, default a headless Claude Code
session) started in the repository with a prompt that points it at the task's startup instructions and tells it to
run every harness operation through `grind.pipeline.gate`, which holds a GPU slot for the Blender renders and Isaac
checks (GRIND_GPU_SLOTS per GPU of --gpus).  At most --agents agents run at a time.  When all builds of an object
have ended, each accepted one is scored - simulation-validated (the harness drop test) and fitted into the
object's head-view mask (`grind.pipeline.fitscore`) - and the best (`rank_key`) goes into objects.json (a new
entry for a new object) with its Blender source as objects/<name>/object.py.  All candidates and their scores are
recorded in runs/<episode>/tasks/<name>-candidates-<time>.json.  Logs: runs/pipeline/objects/<episode>/<name>.<k>.log.
"""
from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

from ..scene.spec import ROOT
from . import schedule

DEFAULT_AGENT = "claude -p --model opus --effort low --output-format json"   # tool permissions: the user's Claude Code settings
GATE = "$GRIND_HARNESS_PYTHON -m grind.pipeline.gate --"


@dataclass(frozen=True)
class BuildSpec:
    name: str
    objective: str
    references: tuple[str, ...]
    prompts: tuple[str, ...] = ()
    asset_kind: str = "auto"
    front_axis: str | None = None
    measurements: str | None = None


def scene_folder(episode: Path) -> Path:
    """scenes/<robot>/<episode> of an episode folder episodes/<robot>/<episode>."""
    return ROOT / "scenes" / episode.parent.name / episode.name


def relative(path: str | Path) -> str:
    """A path inside the repository as written in tracked files: relative to it."""
    path = Path(path)
    if not path.is_absolute():
        return str(path)
    for candidate, root in ((path, ROOT), (path.resolve(), ROOT.resolve())):     # inputs may be links out of the repository
        if candidate.is_relative_to(root):
            return str(candidate.relative_to(root))
    return str(path)


def spec_from_run(name: str, run: str, prompts=()) -> BuildSpec:
    """The objective and inputs of an earlier harness task."""
    record = json.loads((ROOT / run / "run.json").read_text())
    manifest = json.loads((ROOT / run / "input_manifest.json").read_text())
    contract = record.get("asset_contract") or {}
    return BuildSpec(name, record["objective"], tuple(relative(i["source"]) for i in manifest["inputs"]), tuple(prompts),
                     contract.get("kind", "auto"), contract.get("front_axis"))


def build_specs(scene: Path, names: list[str] | None, force: bool) -> list[BuildSpec]:
    """What to build: build.json of each object folder, else the run objects.json names (only with `force`)."""
    listed = {o["name"]: o for o in json.loads((scene / "objects.json").read_text())["objects"]} \
        if (scene / "objects.json").exists() else {}
    folders = sorted(p.parent.name for p in (scene / "objects").glob("*/build.json"))
    candidates = names or sorted(set(folders) | set(listed))
    specs = []
    for name in candidates:
        if name in listed and listed[name].get("run") and not force:
            continue
        build = scene / "objects" / name / "build.json"
        if build.exists():
            raw = json.loads(build.read_text())
            specs.append(BuildSpec(name, raw["objective"], tuple(raw["references"]), tuple(raw.get("prompts", ())),
                                   raw.get("asset_kind", "auto"), raw.get("front_axis"), raw.get("measurements")))
        elif name in listed and listed[name].get("run"):
            specs.append(spec_from_run(name, listed[name]["run"], listed[name].get("prompts", ())))
        else:
            raise FileNotFoundError(f"{name}: no {build.relative_to(ROOT)} and no earlier run in objects.json")
    return specs


def init_command(spec: BuildSpec, tasks: Path, harness: str, blender: str) -> list[str]:
    command = [harness, "task", "init", "--runs", str(tasks), "--objective", spec.objective, "--blender", blender,
               "--asset-kind", spec.asset_kind]
    for reference in spec.references:
        command += ["--reference", str(ROOT / reference)]
    if spec.front_axis:
        command += ["--front-axis", spec.front_axis]
    if spec.measurements:
        command += ["--measurements", str(ROOT / spec.measurements)]
    return command


def prompt(spec: BuildSpec, task: Path, episode: Path) -> str:
    return f"""You build one object model for the GRIND real2sim scene of episode {relative(episode)}: "{spec.name}".

Work in the Real2Worlds2Real task {relative(task)} (repository root is the current directory).  Start by reading
{relative(task / 'external/startup.md')} and {relative(task / 'external/context.json')}, then follow them through to
`accept_result`.  Objective:

{spec.objective}

Run every harness operation through the GPU gate so that parallel agents share the GPU:

    {GATE} $GRIND_HARNESS task call {relative(task)} <operation> --request <workspace request file>

Keep your files in the task's workspace; do not edit other objects, scenes/ or grind/.  Other agents build the other
objects of this scene at the same time.  Finish by accepting the result or, if it cannot be made good, say why."""


def accepted_attempt(task: Path) -> str | None:
    record = json.loads((task / "run.json").read_text())
    return record.get("accepted_attempt") if record.get("status") == "accepted" else None


def record_result(scene: Path, spec: BuildSpec, task: Path, attempt: str, lock: threading.Lock):
    """objects.json gets the new task and attempt; the attempt's Blender source becomes the tracked object.py."""
    with lock:
        path = scene / "objects.json"
        listing = json.loads(path.read_text()) if path.exists() else {"objects": []}
        entry = next((o for o in listing["objects"] if o["name"] == spec.name), None)
        if entry is None:
            entry = {"name": spec.name, "prompts": list(spec.prompts or [spec.name])}
            listing["objects"].append(entry)
        if entry.get("run") != relative(task) or entry.get("attempt") != attempt:
            entry.pop("scale_applied", None)        # those were relative to the old model
            entry.pop("scale_from", None)
        entry.update(run=relative(task), attempt=attempt)
        path.write_text(json.dumps(listing, indent=1) + "\n")
        source = task / "attempts" / attempt / "agent_scene.py"
        if source.exists():
            (scene / "objects" / spec.name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, scene / "objects" / spec.name / "object.py")


def attempt_one(spec: BuildSpec, episode: Path, agent: str, harness: str, blender: str, log: Path,
                env: dict[str, str], tasks: Path) -> dict:
    """One independent build: a new harness task and one agent on it.  Returns what became of it."""
    tasks.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)
    with open(log, "w") as out:
        init = subprocess.run(init_command(spec, tasks, harness, blender), capture_output=True, text=True, cwd=ROOT, env=env)
        out.write(init.stdout + init.stderr)
        if init.returncode != 0:
            return dict(task=None, attempt=None, detail=f"task init failed (exit {init.returncode})")
        task = Path(json.loads(init.stdout[init.stdout.index("{"):])["task"])
        out.write(f"\n== task {relative(task)}\n")
        out.flush()
        code = subprocess.run(shlex.split(agent), input=prompt(spec, task, episode), stdout=out, stderr=subprocess.STDOUT,
                              text=True, cwd=ROOT, env=env).returncode
        attempt = accepted_attempt(task)
        out.write(f"\n== agent exit {code}, accepted attempt {attempt}\n")
    return dict(task=relative(task), attempt=attempt, agent_exit=code)


def validated(task: Path, attempt: str) -> bool:
    """The attempt has a simulator bundle whose rigid-body drop test passed."""
    return any(json.loads(r.read_text()).get("ok") is True for r in (task / "attempts" / attempt).glob("simulator-*/rigid_validation.json"))


def rank_key(candidate: dict) -> tuple:
    """Best first: accepted, simulation-validated, then the head-view fit (IoU, then outline distance)."""
    fit = candidate.get("fit") or {}
    return (bool(candidate.get("attempt")), bool(candidate.get("validated")), fit.get("iou", -1.0), -fit.get("outline_mean_px", 1e9))


def fit_candidate(episode: Path, spec: BuildSpec, candidate: dict, env: dict[str, str]) -> dict | None:
    """`grind.pipeline.fitscore` of an accepted candidate (None when it cannot be fitted, e.g. no object masks yet)."""
    run = subprocess.run([sys.executable, "-m", "grind.pipeline.fitscore", str(episode), spec.name, candidate["task"],
                          candidate["attempt"], "--prompts", *spec.prompts], capture_output=True, text=True, cwd=ROOT, env=env)
    try:
        return json.loads(run.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def select(spec: BuildSpec, episode: Path, scene: Path, candidates: list[dict], lock: threading.Lock,
           env: dict[str, str], record: Path) -> tuple[bool, str]:
    """Score every candidate, keep the best in objects.json and record all of them."""
    for c in candidates:
        if c.get("attempt"):
            c["validated"] = validated(ROOT / c["task"], c["attempt"])
            c["fit"] = fit_candidate(episode, spec, c, env)
    ranked = sorted(candidates, key=rank_key, reverse=True)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text(json.dumps(dict(object=spec.name, chosen=ranked[0] if ranked and ranked[0].get("attempt") else None,
                                      candidates=ranked), indent=1))
    if not ranked or not ranked[0].get("attempt"):
        return False, f"none of {len(candidates)} attempts accepted"
    best = ranked[0]
    record_result(scene, spec, ROOT / best["task"], best["attempt"], lock)
    return True, f"{best['task']} {best['attempt']} fit {best.get('fit')}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", nargs="+", help="only these objects")
    ap.add_argument("--attempts", type=int, default=4, help="independent builds per object, at once; the best is kept")
    ap.add_argument("--agents", type=int, default=8, help="agents at once over all objects (each about 1 GB; their heavy "
                    "tool calls wait for the gate)")
    ap.add_argument("--gpus", default=os.environ.get("GRIND_GPUS", "0"), help="comma-separated GPUs for the gated tool calls")
    ap.add_argument("--gpu-slots", type=int, default=int(os.environ.get("GRIND_GPU_SLOTS", "1")),
                    help="gated tool calls at once per GPU (Blender renders, Isaac checks)")
    ap.add_argument("--agent", default=os.environ.get("GRIND_AGENT", DEFAULT_AGENT), help="agent command; reads the prompt on stdin")
    ap.add_argument("--force", action="store_true", help="rebuild objects that already have a model")
    ap.add_argument("--dry-run", action="store_true", help="print what would be built")
    args = ap.parse_args(argv)
    episode = args.episode if args.episode.is_absolute() else ROOT / args.episode
    scene = scene_folder(episode)
    specs = build_specs(scene, args.objects, args.force)
    if args.dry_run or not specs:
        print(json.dumps([s.__dict__ for s in specs], indent=1) if specs else "nothing to build")
        return 0
    harness, blender = os.environ.get("GRIND_HARNESS"), os.environ.get("GRIND_BLENDER")
    if not (harness and blender):
        sys.exit("source env.local.sh (GRIND_HARNESS, GRIND_BLENDER)")
    env = dict(os.environ, GRIND_GPUS=args.gpus, GRIND_GPU_SLOTS=str(args.gpu_slots))
    lock = threading.Lock()
    logs = ROOT / "runs/pipeline/objects" / episode.name
    tasks = ROOT / "runs" / episode.name / "tasks"
    stamp = time.strftime("%Y%m%dT%H%M%S")
    outcomes: dict[str, list[dict]] = {spec.name: [] for spec in specs}
    steps = []
    for spec in specs:
        for k in range(args.attempts):
            def build(s=spec, k=k):
                try:
                    outcome = attempt_one(s, episode, args.agent, harness, blender, logs / f"{s.name}.{k}.log", env, tasks)
                except Exception as error:      # one broken attempt must not stop the choice among the others
                    outcome = dict(task=None, attempt=None, detail=repr(error))
                outcomes[s.name].append(dict(k=k, **outcome))
                return True, f"{outcome['task']} {outcome['attempt']}"     # the choice is made once all have ended
            steps.append(schedule.Step(f"{spec.name}#{k}", build))
        steps.append(schedule.Step(spec.name, lambda s=spec: select(s, episode, scene, outcomes[s.name], lock, env,
                                                                    tasks / f"{s.name}-candidates-{stamp}.json"),
                                   needs=tuple(f"{spec.name}#{k}" for k in range(args.attempts))))
    results = schedule.run(steps, jobs=args.agents + len(specs),
                           on_change=lambda n, r: print(f"{n}: {r.status} {r.seconds}s {r.detail}", flush=True))
    chosen = {s.name: results[s.name].__dict__ for s in specs}
    print(json.dumps(chosen, indent=1))
    return 0 if all(results[s.name].status == schedule.OK for s in specs) else 1


if __name__ == "__main__":
    sys.exit(main())
