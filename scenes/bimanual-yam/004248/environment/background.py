"""Head-camera background of the episode: per pixel, the median over the frames in which neither the robot nor an
object covers it.  Writes runs/scenes/bimanual-yam-004248/environment/work/head_background.npz (image, count).

    PYTHONPATH=. python scenes/bimanual-yam/004248/environment/background.py
"""
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from evidence import OUT, SCENE_RUN, Evidence
from grind.calib.robot_masks import load_masks

ROBOT_GROW = 11       # px around the SAM robot mask and the rendered robot (cables, motion blur, soft contact shadow)
OBJECT_GROW = 12


def grow(m, px):
    k = 2 * px + 1
    return cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)


def object_masks(name):
    z = np.load(SCENE_RUN / "masks" / f"{name}.npz")
    shape = tuple(z["head_image_shape"])
    m = np.unpackbits(z["head_image_masks"], axis=1)[:, :shape[0] * shape[1]].reshape(-1, *shape).astype(bool)
    return dict(zip(z["head_image_frames"].tolist(), m))


def main():
    E = Evidence()
    robot = load_masks(E.episode, "head_image")
    objects = [object_masks(n) for n in ("tray", "screwdriver")]
    frames = sorted(robot)
    images = E.episode.frames("head_image", frames)
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    stack = np.zeros((len(frames), 480, 640, 3), np.uint8)
    free = np.zeros((len(frames), 480, 640), bool)
    for i, (f, img) in enumerate(zip(frames, images)):
        m = grow(robot[f], ROBOT_GROW) | E.robot_mask(E.head, E.episode.state[f], grow=ROBOT_GROW)
        for o in objects:
            if f in o:
                m |= grow(o[f], OBJECT_GROW)
        # dark things the masks miss (cables): far darker than any part of the table top
        m |= grow(img.astype(np.float32).mean(2) < 70, 4)
        stack[i], free[i] = img, ~m
    count = free.sum(0)
    data = np.where(free[..., None], stack, 0).astype(np.float32)
    data[~free] = np.nan
    median = np.nanmedian(data, axis=0)
    # the camera's exposure / white balance drifts: bring every frame to the common level, then take a high-ish
    # percentile, which prefers the unshadowed look of a pixel over the soft arm shadows passing over it
    gains = np.ones((len(frames), 3), np.float32)
    for _ in range(2):
        for i in range(len(frames)):
            ok = free[i] & (count > 20)
            gains[i] = np.nanmedian(median[ok] / np.maximum(stack[i][ok].astype(np.float32), 1), axis=0)
        median = np.nanpercentile(data * gains[:, None, None, :], 60, axis=0)
    print("frame gains: min", gains.min(0).round(3), "max", gains.max(0).round(3))
    np.save(OUT / "work/head_frame_gains.npy", np.column_stack([frames, gains]))
    median[count == 0] = 0
    (OUT / "work").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "work/head_background.npz", image=median.astype(np.float32), count=count)
    vis = median.clip(0, 255).astype(np.uint8)
    vis[count == 0] = (255, 0, 255)
    cv2.imwrite(str(OUT / "work/head_background.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print("never seen: %.1f%% of the head image; seen in <5 frames: %.1f%%" % (100 * (count == 0).mean(), 100 * (count < 5).mean()))


if __name__ == "__main__":
    main()
