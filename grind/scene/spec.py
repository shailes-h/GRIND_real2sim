"""The objects of an episode's scene, as listed in `scenes/<robot>/<episode>/objects.json` (tracked source).

    {"objects": [{"name": "tin",                      # unique; names the cached masks and the layout entry
                  "prompts": ["small blue box"],      # SAM 3 text prompts that find the object in the camera images
                  "run": "runs/000826/tasks/run-...", # harness run directory of its model, relative to the repository
                  "attempt": "attempt-006",           # the attempt whose object.glb is the model
                  "on": "pot",                        # optional: object it rests on at frame 0 (default: the table)
                  "on_final": "pot",                  # optional: object it rests on at the last frame (default: `on`)
                  "thin_parts": true,                 # optional: SAM 3 tends to miss thin parts of it (a wire handle);
                                                      # where its mask lacks them, the yaw comes from image contrast
                  "scale_applied": 1.07,              # optional: factor already applied to the model's size constants ...
                  "scale_from": "attempt-006"}]}      # ... and the attempt that factor is relative to

An object is listed after the objects it rests on.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCENE_DIR = ROOT / "runs/scenes"


@dataclass(frozen=True)
class ObjectSpec:
    name: str
    prompts: tuple[str, ...]
    run: str
    attempt: str
    on: str | None = None
    on_final: str | None = None
    thin_parts: bool = False
    scale_applied: float = 1.0
    scale_from: str | None = None

    @property
    def glb(self) -> Path:
        return ROOT / self.run / "attempts" / self.attempt / "object.glb"

    def support(self, final: bool) -> str | None:
        return (self.on_final or self.on) if final else self.on


def load_objects(path: Path | str) -> list[ObjectSpec]:
    objects = [ObjectSpec(**o | {"prompts": tuple(o["prompts"])}) for o in json.loads(Path(path).read_text())["objects"]]
    seen: set[str] = set()
    for o in objects:
        if {o.on, o.on_final} - {None} - seen:
            raise ValueError(f"{o.name} rests on an object that is not listed before it")
        seen.add(o.name)
    return objects


def scene_dir(uid: str) -> Path:
    """Output folder of an episode, e.g. runs/scenes/bimanual-yam-000826."""
    return SCENE_DIR / uid.replace("/", "-")
