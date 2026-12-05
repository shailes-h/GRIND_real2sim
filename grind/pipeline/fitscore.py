"""How well one candidate object model matches the episode: fitted into the object's head-view mask at the first frame.

    python -m grind.pipeline.fitscore episodes/bimanual-yam/000826 pot runs/000826/tasks/run-... attempt-006 [--prompts metal pot]

Prints {"iou", "outline_mean_px", "scale"}: silhouette overlap and mean outline distance (recorded pixels) of the
model at its best pose and size on the table plane, and that size relative to the model as built.  Every candidate
of an object is fitted the same way (on the table, even when the object rests on another one), so the numbers rank
candidates; they are not the layout.  Needs the calibration and the object masks (`grind.scene.masks`).
"""
from __future__ import annotations

import argparse
import json

from ..data.episode import Episode
from ..scene.layout import Scene
from ..scene.spec import ObjectSpec


def fit_score(episode: Episode, name: str, run: str, attempt: str, prompts=()) -> dict:
    spec = ObjectSpec(name, tuple(prompts) or (name,), run, attempt)
    scene = Scene(episode, [spec])
    pose, fitter, _ = scene.fit(spec, False, {}, free_scale=True)
    residuals = fitter.residuals(pose).to_dict()
    return dict(iou=residuals["iou"], outline_mean_px=residuals["outline_mean_px"], scale=round(float(pose.scale), 4))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode")
    ap.add_argument("name")
    ap.add_argument("run")
    ap.add_argument("attempt")
    ap.add_argument("--prompts", nargs="*", default=())
    args = ap.parse_args()
    print(json.dumps(fit_score(Episode(args.episode), args.name, args.run, args.attempt, args.prompts)))


if __name__ == "__main__":
    main()
