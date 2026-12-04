"""Robot masks for calibration, from SAM 3 (the only step of `grind.calib` that needs the GPU).

Runs in the perception environment (torch + transformers with SAM 3); everything else in `grind.calib`
only reads the cached result:

    python -m grind.calib.robot_masks episodes/bimanual-yam/000826

writes runs/calib/masks/<robot>-<episode>/<camera>.npz with `frames` (indices) and `masks` (bit-packed):
head_image  - both arms, found by a text prompt, so no calibration is needed to get them;
left_image, right_image - the two fingers of the gripper that carries the camera, found by a point prompt at
              the place the station model's wrist camera puts each finger (good to ~10 px, fingers are ~50 px).
"""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from ..data.episode import Episode
from ..robots.yam import ARMS, YamStation
from .camera import Camera
from .silhouette import RobotModel, render

ROOT = Path(__file__).resolve().parents[2]
MASK_DIR = ROOT / "runs/calib/masks"
SAM3_WEIGHTS = ROOT / "third_party/sam3_weights"
PROMPT = "robotic arm"      # of the prompts tried, the only one that finds both arms in every pose
SCORE_THRESHOLD = 0.25      # SAM 3 scores the folded arms low (0.3-0.5); its masks are still tight
D405_FOCAL = 400.0          # px at 640x480, wrist cameras; start value for `grind.calib.wrist`


def mask_file(episode: Episode, cam: str) -> Path:
    return MASK_DIR / episode.meta["uid"].replace("/", "-") / f"{cam}.npz"


def load_masks(episode: Episode, cam: str) -> dict[int, np.ndarray]:
    """Frame index -> boolean (H, W) robot mask, for the frames that were segmented."""
    z = np.load(mask_file(episode, cam))
    h, w = z["shape"]
    masks = np.unpackbits(z["masks"], axis=1)[:, :h * w].reshape(-1, h, w).astype(bool)
    return dict(zip(z["frames"].tolist(), masks))


def save_masks(episode: Episode, cam: str, frames: np.ndarray, masks: list[np.ndarray]) -> Path:
    out = mask_file(episode, cam)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, frames=frames, shape=np.array(masks[0].shape),
                        masks=np.packbits(np.array(masks).reshape(len(masks), -1), axis=1))
    return out


def segment_arms(episode: Episode, step: int) -> Path:
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    processor = Sam3Processor.from_pretrained(SAM3_WEIGHTS)
    model = Sam3Model.from_pretrained(SAM3_WEIGHTS).to("cuda").eval()
    frames = np.arange(0, len(episode), step)
    masks = []
    for image in episode.frames("head_image", frames):
        inputs = processor(images=Image.fromarray(image), text=PROMPT, return_tensors="pt").to("cuda")
        with torch.no_grad():
            outputs = model(**inputs)
        result = processor.post_process_instance_segmentation(
            outputs, threshold=SCORE_THRESHOLD, mask_threshold=0.5, target_sizes=[image.shape[:2]])[0]
        instances = result["masks"].cpu().numpy().astype(bool)
        masks.append(instances.any(0) if len(instances) else np.zeros(image.shape[:2], bool))
    return save_masks(episode, "head_image", frames, masks)


def nominal_wrist_camera(station: YamStation, state: np.ndarray, arm: str, shape=(480, 640)) -> Camera:
    """The station model's wrist camera for one state (14,)."""
    return Camera.centred(shape[1], shape[0], D405_FOCAL * shape[1] / 640, station.link_poses(state)[f"{arm}_camera"][0])


def segment_fingers(episode: Episode, step: int) -> list[Path]:
    import torch
    from PIL import Image
    from transformers import Sam3TrackerModel, Sam3TrackerProcessor

    processor = Sam3TrackerProcessor.from_pretrained(SAM3_WEIGHTS)
    model = Sam3TrackerModel.from_pretrained(SAM3_WEIGHTS).to("cuda").eval()
    station = YamStation()
    robot = RobotModel(station, cell=0.002)
    frames = np.arange(0, len(episode), step)
    out = []
    for arm in ARMS:
        masks = []
        for f, image in zip(frames, episode.frames(f"{arm}_image", frames)):
            camera = nominal_wrist_camera(station, episode.state[f], arm, image.shape[:2])
            fingers = np.zeros(image.shape[:2], bool)
            for side in ("left", "right"):
                expected = render(camera, robot.triangles(episode.state[f], f"{arm}_tip_{side}"))
                if expected.sum() < 500:
                    continue
                depth = cv2.distanceTransform(np.pad(expected, 1).astype(np.uint8), cv2.DIST_L2, 5)[1:-1, 1:-1]
                y, x = np.unravel_index(depth.argmax(), depth.shape)        # the point deepest inside the finger
                inputs = processor(images=Image.fromarray(image), input_points=[[[[float(x), float(y)]]]],
                                   input_labels=[[[1]]], return_tensors="pt").to("cuda")
                with torch.no_grad():
                    outputs = model(**inputs, multimask_output=True)
                proposals = processor.post_process_masks(outputs.pred_masks.cpu(), inputs["original_sizes"])[0][0]
                proposals = proposals.numpy().astype(bool)
                # of SAM's three proposals (part / object / group) take the finger-sized one
                fingers |= min(proposals, key=lambda m: abs(np.log(max(m.sum(), 1) / expected.sum())))
            masks.append(fingers)
        out.append(save_masks(episode, f"{arm}_image", frames, masks))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+", type=Path)
    ap.add_argument("--step", type=int, default=4, help="segment every step-th frame")
    args = ap.parse_args()
    for folder in args.episodes:
        episode = Episode(folder)
        print(segment_arms(episode, args.step), *segment_fingers(episode, args.step), sep="\n")


if __name__ == "__main__":
    main()
