"""Outline of the table top from the recorded head view: straight lines fitted to the far, left and right edges of
the SAM 3 table mask (2x up-sampled first frames), put on the table plane.  The layout's rectangle is not used for
the right side: there the mask edge runs 4 degrees off the rectangle (the top is not square to its other sides
in this calibration), which would be 10 px in the head view.  Writes measure/table_outline.json.
"""
import json

import cv2
import numpy as np

import room
from common import SCENE, SRC, load, on_plane
from grind.calib.robot_masks import load_masks
from grind.calib.silhouette import boundary

episode, head, station, wrist, layout = load()
z = layout["table"]["plane"]["height"]
m = np.load(SCENE / "masks/table.npz")
h, w = m["initial_shape"]
mask = np.unpackbits(m["initial_masks"][0])[:h * w].reshape(h, w).astype(bool)
s = w / 640
robot = cv2.resize(cv2.dilate(load_masks(episode, "head_image")[0].astype(np.uint8), np.ones((25, 25), np.uint8)), (w, h)) > 0
ys, xs = np.nonzero(boundary(mask) & ~robot)
uv = (np.stack([xs, ys], 1) + 0.5) / s - 0.5
select = dict(far=(uv[:, 1] < 112) & (uv[:, 0] > 90) & (uv[:, 0] < 510),
              left=(uv[:, 0] < 75) & (uv[:, 1] > 125) & (uv[:, 1] < 350),
              right=(uv[:, 0] > 515) & (uv[:, 1] > 125) & (uv[:, 1] < 255))


def fit(points):
    """Total least squares line with two rounds of outlier rejection: point on the line, unit direction."""
    keep = np.ones(len(points), bool)
    for _ in range(3):
        c = points[keep].mean(0)
        d = np.linalg.svd(points[keep] - c)[2][0]
        r = np.abs((points - c) @ np.array([-d[1], d[0]]))
        keep = r < max(0.002, 2.5 * np.median(r[keep]))
    return c, d, float(np.sqrt((r[keep] ** 2).mean())), int(keep.sum())


def meet(a, b):
    t = np.linalg.solve(np.stack([a[1], -b[1]], 1), b[0] - a[0])
    return a[0] + t[0] * a[1]


lines = {}
for name, sel in select.items():
    lines[name] = fit(on_plane(head, uv[sel], z)[:, :2])
    print(name, "points", lines[name][3], "rms mm", round(lines[name][2] * 1000, 2), "direction deg",
          round(float(np.degrees(np.arctan2(lines[name][1][1], lines[name][1][0]))) % 180, 2))
far_l, far_r = meet(lines["far"], lines["left"]), meet(lines["far"], lines["right"])
near = (np.array([room.TABLE_NEAR_EDGE_X, 0.0]), np.array([0.0, 1.0]))
near_l, near_r = meet(near, lines["left"]), meet(near, lines["right"])
out = dict(far_left=far_l.tolist(), far_right=far_r.tolist(), near_right=near_r.tolist(), near_left=near_l.tolist(),
           note="near corners: side lines extended to the assumed near edge under the rail",
           width_far=float(np.linalg.norm(far_l - far_r)), layout_corners=layout["table"]["extent"]["corners"])
(SRC / "measure/table_outline.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
