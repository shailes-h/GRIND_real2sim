"""Intensity and colour of the ceiling fittings and of the ambient light, from the head camera.

`build_scene.py -- --basis` renders the head view once per light (linear, robot in place, unit strength).  The
recorded frame, decoded to linear light, is a non-negative combination of those images on the bare table; the
weights per colour channel are the lights' RGB strengths.  The fittings no view locates (all but the first) are
tied to one another by a prior so that the fit cannot switch single ones off or inflate them freely.
Writes measure/lights.json (read by build_scene.py).
"""
import json

import cv2
import numpy as np
from scipy.optimize import nnls

import room
from common import SCENE, SRC, WORK, load
from grind.calib.robot_masks import load_masks
from grind.calib.silhouette import RobotModel, render

BASIS_POWER_W, BASIS_WORLD = 20.0, 0.5
episode, head, station, wrist, layout = load()
real = cv2.imread(str(WORK / "real_head_000.png"))[..., ::-1] / 255.0
real = np.where(real <= 0.04045, real / 12.92, ((real + 0.055) / 1.055) ** 2.4)
names = [*range(len(room.LIGHTS)), "world"]
basis = [cv2.imread(str(WORK / f"basis_{n}.png"), cv2.IMREAD_UNCHANGED)[..., :3][..., ::-1] / 65535.0 for n in names]
table = cv2.imread(str(SCENE / "environment/renders/blender_head_000_table_mask.png"), cv2.IMREAD_GRAYSCALE) > 127
robot = load_masks(episode, "head_image")[0] | render(head, RobotModel(station, 0.004).triangles(episode.state[0]))
occluder = cv2.dilate(robot.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31)))
for name in ("pot", "ball", "tin"):
    m = np.load(SCENE / "masks" / f"{name}.npz")
    h, w = m["head_image_shape"]
    occluder |= cv2.dilate(np.unpackbits(m["head_image_masks"][0])[:h * w].reshape(h, w), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (41, 41)))
bare = cv2.erode(table.astype(np.uint8), np.ones((13, 13), np.uint8)).astype(bool) & (occluder == 0)
bare[450:] = False
PRIOR = 0.3                 # weight of "unlocated fittings are as strong as the located one", relative to the data
weights = np.zeros((len(names), 3))
for ch in range(3):
    A = np.stack([cv2.GaussianBlur(b[..., ch], (0, 0), 4)[bare] for b in basis], 1)
    y = cv2.GaussianBlur(real[..., ch], (0, 0), 4)[bare]
    rows, rhs = [A], [y]
    scale = PRIOR * np.sqrt(len(y)) * A[:, 0].mean()
    for k in range(2, len(room.LIGHTS)):
        r = np.zeros(len(names))
        r[1], r[k] = scale, -scale
        rows.append(r[None])
        rhs.append([0.0])
    weights[:, ch], _ = nnls(np.concatenate(rows), np.concatenate(rhs))
    fit = A @ weights[:, ch]
    print("channel", ch, "weights", weights[:, ch].round(3), "rms residual (linear)", float(np.sqrt(((fit - y) ** 2).mean())).__round__(4),
          "mean", float(y.mean()).__round__(3))
out = dict(lights=(weights[:-1] * BASIS_POWER_W).tolist(), world=(weights[-1] * BASIS_WORLD).tolist(),
           note="RGB Cycles watts per ceiling fitting (room.LIGHTS order) and RGB world radiance; fitted on head frame 0")
(SRC / "measure/lights.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out))
