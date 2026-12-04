"""Independent check of the wrist calibration: the other arm, seen by a wrist camera.

Nothing of this enters the wrist fit.  Where the other arm is in a wrist camera's view, its position follows
from FK of both arms, the arm spacing measured by the head calibration and the wrist mount; SAM 3 finds it in
the image from the text prompt.  Needs the perception environment:

    python -m grind.calib.wrist_check episodes/bimanual-yam/000826
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..data.episode import Episode
from ..robots.yam import ARMS
from . import head
from .robot_masks import PROMPT, SAM3_WEIGHTS, SCORE_THRESHOLD
from .silhouette import RobotModel, boundary, boundary_distances, iou, render
from .wrist import slow_frames, wrist_camera

MIN_VISIBLE_PX = 4000      # the other arm must cover this much of the wrist image, away from the image border


def check(episode: Episode, out: Path, max_frames: int = 12) -> dict:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
    sam = Sam3Model.from_pretrained(SAM3_WEIGHTS).to("cuda").eval()
    _, station = head.load(out / "head.json")
    record = json.loads((out / "wrist.json").read_text())
    robot = RobotModel(station)
    report = {}
    for arm, other in zip(ARMS, ARMS[::-1]):
        visible = []
        for f in slow_frames(episode)[::4]:
            expected = render(wrist_camera(record, station, episode.state[f], arm), robot.triangles(episode.state[f], other))
            if expected[20:-20, 20:-20].sum() > MIN_VISIBLE_PX:
                visible.append((int(f), expected))
        visible = visible[::max(1, len(visible) // max_frames)][:max_frames]
        rows, tiles = [], []
        for (f, expected), image in zip(visible, episode.frames(f"{arm}_image", [f for f, _ in visible])):
            inputs = processor(images=Image.fromarray(image), text=PROMPT, return_tensors="pt").to("cuda")
            with torch.no_grad():
                outputs = sam(**inputs)
            found = processor.post_process_instance_segmentation(
                outputs, threshold=SCORE_THRESHOLD, mask_threshold=0.5, target_sizes=[image.shape[:2]])[0]["masks"]
            mask = head.clean_mask(found.cpu().numpy().astype(bool).any(0)) if len(found) else np.zeros_like(expected)
            if mask.sum() < MIN_VISIBLE_PX / 4:
                continue
            to_mask, to_model = boundary_distances(expected, mask)
            rows.append(dict(frame=f, iou=round(iou(expected, mask), 3),
                             outline_median_px=round(float(np.median(np.concatenate([to_mask, to_model]))), 1)))
            image = image.copy()
            image[boundary(mask)] = (255, 0, 255)
            image[boundary(expected)] = (0, 255, 0)
            cv2.putText(image, str(f), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
            tiles.append(image)
        report[arm] = dict(frames=rows)
        if rows:
            report[arm].update(iou_median=float(np.median([r["iou"] for r in rows])),
                               outline_median_px=float(np.median([r["outline_median_px"] for r in rows])))
            cv2.imwrite(str(out / f"wrist_check_{arm}.jpg"), cv2.cvtColor(np.concatenate(tiles[:6], 1), cv2.COLOR_RGB2BGR))
    (out / "wrist_check.json").write_text(json.dumps(report, indent=1))
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+", type=Path)
    args = ap.parse_args()
    for folder in args.episodes:
        episode = Episode(folder)
        report = check(episode, head.OUT_DIR / episode.meta["uid"].replace("/", "-"))
        print(episode.meta["uid"], {arm: {k: v for k, v in r.items() if k != "frames"} | dict(n=len(r["frames"]))
                                    for arm, r in report.items()})


if __name__ == "__main__":
    main()
