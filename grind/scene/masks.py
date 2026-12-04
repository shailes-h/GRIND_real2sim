"""Object masks from SAM 3 text prompts (the only step of `grind.scene` that needs the GPU).

Runs in the perception environment; everything else in `grind.scene` only reads the cached result:

    python -m grind.scene.masks episodes/bimanual-yam/000826 \
        --objects scenes/bimanual-yam/000826/objects.json

writes runs/scenes/<robot>-<episode>/masks/<object>.npz with, per camera, the segmented frame indices, the
SAM 3 score of the object in each (0 = not found) and the bit-packed masks:
head_image              - every `--step`-th frame, for the track of the object over the episode;
left_image, right_image - the same frames of the wrist cameras, for the cross-check;
initial, final          - the head view of the scene at either end of the episode: the mean of the first / last
                          END_FRAMES frames (averages out compression noise; the robot hardly moves in them),
                          enlarged UPSCALE times before segmentation so that the outline is finer than a recorded
                          pixel.
and masks/table.npz with the table top in the `initial` view.

SAM 3 finds an object under some wordings and not under others, differently per camera, so an object has a
few prompts and the best-scoring instance over all of them is taken.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..calib.robot_masks import SAM3_WEIGHTS
from ..data.episode import Episode
from .spec import ObjectSpec, load_objects, scene_dir

CAMERAS = ("head_image", "left_image", "right_image")
UPSCALE = 2
END_FRAMES = 8              # frames averaged for the `initial` and `final` views
SCORE_THRESHOLD = 0.3
TABLE = "table"             # name of the table's mask file
TABLE_PROMPTS = ("table top",)


def mask_file(uid: str, name: str) -> Path:
    return scene_dir(uid) / "masks" / f"{name}.npz"


def end_frames(n: int, final: bool) -> np.ndarray:
    return np.arange(n - END_FRAMES, n) if final else np.arange(END_FRAMES)


def end_image(episode: Episode, final: bool) -> np.ndarray:
    """Mean head image over the frames at one end of the episode, enlarged UPSCALE times (RGB uint8)."""
    mean = np.mean(episode.frames("head_image", end_frames(len(episode), final)), axis=0).round().astype(np.uint8)
    return cv2.resize(mean, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)


def pack(masks: list[np.ndarray]) -> dict:
    return dict(shape=np.array(masks[0].shape), masks=np.packbits(np.array(masks).reshape(len(masks), -1), axis=1))


def unpack(z, prefix: str) -> np.ndarray:
    h, w = z[f"{prefix}_shape"]
    return np.unpackbits(z[f"{prefix}_masks"], axis=1)[:, :h * w].reshape(-1, h, w).astype(bool)


def load_masks(uid: str, name: str) -> dict:
    """View name -> (frames, scores, masks) as far as segmented; `initial` and `final` hold one enlarged mask."""
    z = np.load(mask_file(uid, name))
    return {view: (z[f"{view}_frames"], z[f"{view}_scores"], unpack(z, view))
            for view in (*CAMERAS, "initial", "final") if f"{view}_frames" in z}


class Segmenter:
    def __init__(self):
        import torch
        from transformers import Sam3Model, Sam3Processor

        self.torch = torch
        self.processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
        self.model = Sam3Model.from_pretrained(SAM3_WEIGHTS).to("cuda").eval()

    def __call__(self, image: np.ndarray, prompts: tuple[str, ...]) -> tuple[np.ndarray, float]:
        """The best-scoring instance of any of the prompts in an RGB image: (mask, score), or an empty mask and 0."""
        from PIL import Image

        best = np.zeros(image.shape[:2], bool), 0.0
        for prompt in prompts:
            inputs = self.processor(images=Image.fromarray(image), text=prompt, return_tensors="pt").to("cuda")
            with self.torch.no_grad():
                outputs = self.model(**inputs)
            found = self.processor.post_process_instance_segmentation(
                outputs, threshold=SCORE_THRESHOLD, mask_threshold=0.5, target_sizes=[image.shape[:2]])[0]
            if len(found["scores"]) and float(found["scores"].max()) > best[1]:
                i = int(found["scores"].argmax())
                best = found["masks"][i].cpu().numpy().astype(bool), float(found["scores"][i])
        return best


def segment(episode: Episode, objects: list[ObjectSpec], step: int) -> list[Path]:
    sam = Segmenter()
    targets = {o.name: o.prompts for o in objects}
    record = {name: {} for name in (*targets, TABLE)}

    def add(view: str, frames: np.ndarray, images: list[np.ndarray], names):
        for name in names:
            masks, scores = zip(*(sam(image, (targets | {TABLE: TABLE_PROMPTS})[name]) for image in images))
            packed = pack(list(masks))
            record[name].update({f"{view}_frames": frames, f"{view}_scores": np.array(scores),
                                 f"{view}_shape": packed["shape"], f"{view}_masks": packed["masks"]})

    frames = np.arange(0, len(episode), step)
    for cam in CAMERAS:
        add(cam, frames, episode.frames(cam, frames), targets)
    add("initial", end_frames(len(episode), False), [end_image(episode, False)], record)
    add("final", end_frames(len(episode), True), [end_image(episode, True)], targets)
    out = []
    for name, arrays in record.items():
        out.append(mask_file(episode.meta["uid"], name))
        out[-1].parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out[-1], **arrays)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", type=Path, required=True, help="objects.json of the episode's scene")
    ap.add_argument("--step", type=int, default=4, help="segment every step-th frame of each camera")
    args = ap.parse_args()
    print(*segment(Episode(args.episode), load_objects(args.objects), args.step), sep="\n")


if __name__ == "__main__":
    main()
