"""The steps that turn an extracted episode into a replayed, rendered scene, as `grind.pipeline.schedule` steps.

    calibrate   robot masks (SAM 3, GPU) -> head camera -> wrist cameras            runs/calib/<uid>/
    objects     object masks (SAM 3, GPU) -> parallel builds per object, best kept scenes/<robot>/<episode>/objects.json
                (`grind.pipeline.objects`)
    layout      metric layout                                                      runs/scenes/<uid>/layout.json
    replay      physics only (Isaac Sim 6, CPU PhysX)                              runs/replay/<episode>/
    render      only a replay that `accepted` passes (whole GPU, path traced)      runs/replay/<episode>/*.mp4
    compare     real and simulated views side by side                              runs/replay/<episode>/side_by_side_*.mp4

The layout needs the object models (it fits them to the masks), so objects come before it; the masks only need
the prompts and come first, so that the object builds can be scored against them.  Steps whose outputs
exist are not run again.  Pure Python: builds command lines, runs nothing itself.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

from ..scene.spec import ROOT
from .schedule import Step

STAGES = ("calibrate", "objects", "layout", "replay", "render")
GPU_SHARE = dict(masks=0.5, replay=0.25, render=1.0)     # of one GPU; a path-traced render takes all of it
# Peak RAM (GB) per step, for the scheduler's memory budget.  An Isaac Sim process takes 8-16 GB.
MEMORY_GB = dict(masks=8, calibrate=8, objects=8, layout=6, isaac=16)
GATE = ("-m", "grind.pipeline.gate", "--")                  # Isaac steps share the GPU/memory gate with the object builds


def pythons() -> dict[str, str]:
    """Interpreter per kind of step: plain (this one), perception (SAM 3) and Isaac Sim 6."""
    return dict(plain=sys.executable, perception=os.environ.get("GRIND_PERCEPTION_PYTHON", sys.executable),
                isaac=os.environ.get("GRIND_ISAACSIM6_PYTHON", ""))


def accepted(replay: Path) -> bool:
    """A replay worth rendering: it ran to the end and, for every object, the support at the end is the real one,
    the object came to rest, and a grasp of it (if the recording has one) lifts and carries it."""
    try:
        tracking = json.loads((replay / "tracking.json").read_text())
    except FileNotFoundError:
        return False
    if tracking.get("seconds") is not None:
        return False
    scores = replay / "scores.json"
    if not scores.exists():
        return True                 # robot only: nothing to get wrong
    for o in json.loads(scores.read_text())["objects"].values():
        if not (o.get("support_ok") and o.get("at_rest")):
            return False
        grasp = o.get("grasp")
        if grasp and not (grasp.get("lifted") and grasp.get("carried")):
            return False
    return True


def episode_steps(episode: Path, stages=STAGES, render: str = "accepted", force: bool = False, agents: int = 8,
                  gpus: str = "0", out: Path | None = None, attempts: int = 4) -> list[Step]:
    """Steps of one episode folder (episodes/<robot>/<episode>), named "<episode>/<step>"; `render`: accepted, all or none."""
    py = pythons()
    uid = f"{episode.parent.name}/{episode.name}"
    tag = uid.replace("/", "-")
    scene = ROOT / "scenes" / episode.parent.name / episode.name
    calib = ROOT / "runs/calib" / tag
    layout = ROOT / "runs/scenes" / tag
    replay = out or ROOT / "runs/replay" / episode.name
    logs = ROOT / "runs/pipeline/logs" / episode.name
    corrections = scene / "replay.json"
    name = lambda step: f"{episode.name}/{step}"
    steps: list[Step] = []

    def add(step: str, command, needs=(), gpu=0.0, outputs=(), memory="calibrate", **kw):
        previous = [s.name for s in steps]
        needs = tuple(name(n) for n in needs if name(n) in previous)
        steps.append(Step(name(step), command, needs, gpu, tuple(outputs), logs / f"{step}.log", cwd=ROOT, force=force,
                          memory_gb=MEMORY_GB[memory], **kw))

    if "calibrate" in stages:
        add("robot_masks", [py["perception"], "-m", "grind.calib.robot_masks", str(episode)], gpu=GPU_SHARE["masks"],
            outputs=[ROOT / "runs/calib/masks" / tag / "head_image.npz"])
        add("head", [py["plain"], "-m", "grind.calib.head", str(episode)], ["robot_masks"], outputs=[calib / "head.json"])
        add("wrist", [py["plain"], "-m", "grind.calib.wrist", str(episode)], ["head"], outputs=[calib / "wrist.json"])
    if "layout" in stages or "objects" in stages:      # masks need only the prompts; the object fit scores use them
        add("object_masks", [py["perception"], "-m", "grind.scene.masks", str(episode), "--objects", str(scene / "objects.json")],
            ["wrist"], gpu=GPU_SHARE["masks"], outputs=[layout / "masks/table.npz"], memory="masks")
    if "objects" in stages:
        add("objects", [py["plain"], "-m", "grind.pipeline.objects", str(episode), "--attempts", str(attempts),
                        "--agents", str(agents), "--gpus", gpus] + (["--force"] if force else []), ["object_masks", "wrist"], memory="objects")
    if "layout" in stages:
        add("layout", [py["plain"], "-m", "grind.scene.layout", str(episode), "--objects", str(scene / "objects.json")],
            ["objects", "object_masks"], outputs=[layout / "layout.json"], memory="layout")
    if "replay" in stages:
        add("replay", [py["plain"], *GATE, py["isaac"], "-m", "grind.sim.replay", str(episode), "--out", str(replay)]
            + (["--corrections", str(corrections)] if corrections.exists() else []),
            ["layout", "wrist"], gpu=GPU_SHARE["replay"], outputs=[replay / "replay.npz", replay / "tracking.json"],
            memory="isaac", exclusive="isaac")
    if "render" in stages and render != "none":
        add("render", [py["plain"], *GATE, py["isaac"], "-m", "grind.sim.render", str(replay)], ["replay"], gpu=GPU_SHARE["render"],
            memory="isaac", exclusive="isaac",
            outputs=[replay / f"{camera}.mp4" for camera in ("head_image", "left_image", "right_image")] + [replay / "head_mask.npz"],
            when=None if render == "all" else (lambda: accepted(replay)))
        add("compare", [py["isaac"], "-m", "grind.sim.compare", str(episode), str(replay)], ["render"],
            outputs=[replay / "side_by_side_head_image.mp4"], memory="layout")
    return steps
