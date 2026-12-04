"""Table-top texture: head frames rectified onto the table plane, robot / objects / shadows removed.

Per texel, the samples of all frames in which neither the robot (SAM 3 mask + rendered model, dilated; includes
the cables) nor an object (SAM 3 masks, dilated) covers it are collected; the 65th percentile per channel is
kept, which rejects the moving soft shadows of the arms.  Texels no frame shows are reported and left for
`table_finish.py` to inpaint.  Output: work/table_raw.png, work/table_seen.png (number of clean samples).
"""
import cv2
import numpy as np

from common import SCENE, WORK, frames, load
from grind.calib.robot_masks import load_masks
from grind.calib.silhouette import RobotModel, render

RES = 0.001                                     # m per texel
X0, X1, Y0, Y1 = -0.15, 0.75, -0.65, 0.31       # station-frame extent of the texture
PERCENTILE = 0.65
episode, head, station, wrist, layout = load()
z = layout["table"]["plane"]["height"]
xs = np.arange(X1, X0, -RES) - RES / 2          # rows: far side on top
ys = np.arange(Y1, Y0, -RES) - RES / 2          # columns: the robot's left on the left (as in the head view)
X, Y = np.meshgrid(xs, ys, indexing="ij")
uv, _ = head.project(np.stack([X, Y, np.full_like(X, z)], -1))
mapx, mapy = uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)
in_view = (mapx >= 0) & (mapx <= 639) & (mapy >= 0) & (mapy <= 479)

video = frames(episode, "head_image")
robot = load_masks(episode, "head_image")
model = RobotModel(station, cell=0.004)
objects = {}
for name in ("pot", "ball", "tin"):
    m = np.load(SCENE / "masks" / f"{name}.npz")
    h, w = m["head_image_shape"]
    masks = np.unpackbits(m["head_image_masks"], axis=1)[:, :h * w].reshape(-1, h, w).astype(bool)
    objects[name] = dict(zip(m["head_image_frames"].tolist(), masks))
k_robot = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
k_obj = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (21, 21))
use = sorted(robot)
stack = np.zeros((len(use),) + X.shape + (3,), np.uint8)
valid = np.zeros((len(use),) + X.shape, bool)
for i, f in enumerate(use):
    occ = robot[f] | render(head, model.triangles(episode.state[f])) | render(head, model.triangles(episode.state[max(f - 2, 0)]))
    occ = cv2.dilate(occ.astype(np.uint8), k_robot)
    obj = np.zeros_like(occ)
    for name, per_frame in objects.items():
        if f in per_frame:
            obj |= per_frame[f].astype(np.uint8)
    occ |= cv2.dilate(obj, k_obj)
    stack[i] = cv2.remap(np.ascontiguousarray(video[f]), mapx, mapy, cv2.INTER_LINEAR)
    valid[i] = (cv2.remap(occ, mapx, mapy, cv2.INTER_NEAREST) == 0) & in_view
count = valid.sum(0)
stack[~valid] = 0
stack.sort(axis=0)                               # invalid samples (0) first
index = (len(use) - count) + np.round(PERCENTILE * np.maximum(count - 1, 0)).astype(int)
index = np.clip(index, 0, len(use) - 1)
out = np.take_along_axis(stack, index[None, ..., None], axis=0)[0]
out[count == 0] = 0
cv2.imwrite(str(WORK / "table_raw.png"), out[..., ::-1])
cv2.imwrite(str(WORK / "table_seen.png"), np.clip(count, 0, 255).astype(np.uint8))
np.save(WORK / "table_count.npy", count.astype(np.uint16))
print("texture", out.shape, "frames", len(use), "never seen", float((count == 0).mean()), "seen < 5 times", float((count < 5).mean()))
