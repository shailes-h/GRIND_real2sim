"""Queue episodes through the scene pipeline with a limit on concurrent steps.

    python -m grind.pipeline run episodes/bimanual-yam/000826 episodes/bimanual-yam/004248 [--jobs 3] [--gpus 0]
        [--stages calibrate objects layout replay render] [--render accepted|all|none] [--force]

Stages and their order: `grind.pipeline.stages`.  Each step starts as soon as the steps it needs have succeeded, a
job slot is free and a GPU has room for its share (a path-traced render takes a whole GPU, a SAM 3 pass half, a
physics replay a quarter), so one episode's render overlaps the next one's physics.  The defaults suit one
RTX 5090.  A summary goes to runs/pipeline/<time>.json, step logs to runs/pipeline/logs/<episode>/.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from ..scene.spec import ROOT
from . import schedule
from .stages import STAGES, episode_steps


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m grind.pipeline", description=__doc__.split("\n")[0])
    commands = ap.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="run episodes through the stages")
    run.add_argument("episodes", nargs="+", type=Path)
    run.add_argument("--jobs", type=int, default=3, help="steps at once over all episodes")
    run.add_argument("--gpus", default="0", help="comma-separated GPU indices")
    run.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    run.add_argument("--render", choices=("accepted", "all", "none"), default="accepted", help="which replays to render")
    run.add_argument("--memory-gb", type=float, default=40, help="RAM budget of the steps running at once (default for 60 GB)")
    run.add_argument("--agents", type=int, default=8, help="object agents at once per episode")
    run.add_argument("--attempts", type=int, default=4, help="independent builds per object; the best is kept")
    run.add_argument("--replay-root", type=Path, default=Path("runs/replay"), help="replays go to <this>/<episode>")
    run.add_argument("--force", action="store_true", help="run steps again even where their outputs exist")
    run.add_argument("--dry-run", action="store_true", help="list the steps")
    args = ap.parse_args(argv)

    gpus = [g for g in args.gpus.split(",") if g]
    steps = []
    for episode in args.episodes:
        episode = episode if episode.is_absolute() else ROOT / episode
        if not episode.is_dir():
            sys.exit(f"no episode folder {episode}")
        replay_root = args.replay_root if args.replay_root.is_absolute() else ROOT / args.replay_root
        steps += episode_steps(episode, args.stages, args.render, args.force, args.agents, args.gpus, replay_root / episode.name, args.attempts)
    if args.dry_run:
        for s in steps:
            print(f"{s.name:28} gpu {s.gpu:4}  needs {', '.join(s.needs) or '-'}")
        return 0
    started = time.time()
    stamp = time.strftime("%Y%m%dT%H%M%S")
    log = lambda name, r: print(f"{time.time() - started:7.0f}s  {name:28} {r.status:12} {r.seconds:7.1f}s {r.detail}", flush=True)
    results = schedule.run(steps, jobs=args.jobs, gpus=gpus, on_change=log, memory_gb=args.memory_gb)
    summary = dict(episodes=[str(e) for e in args.episodes], jobs=args.jobs, gpus=gpus, wall_s=round(time.time() - started, 1),
                   steps={n: r.__dict__ for n, r in results.items()})
    out = ROOT / "runs/pipeline" / f"{stamp}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=1))
    print(f"summary: {out.relative_to(ROOT)}")
    return 0 if all(r.status != schedule.FAILED for r in results.values()) else 1


if __name__ == "__main__":
    sys.exit(main())
