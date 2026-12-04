"""Correction of the right wrist camera for this environment work: a fixed rotation in the camera frame that puts
the table outline measured by the head camera (table_outline.json) onto the table edges clicked in right wrist
frames 0 and 521.  The calibrated right wrist camera misses them by ~20 px; the left one needs no correction.
The result is the constant RIGHT_WRIST_FIX_DEG in common.py.
"""
import json

import cv2
import numpy as np
from scipy.optimize import least_squares

from common import SRC, load, wrist_cam

episode, head, station, wrist, layout = load()
c = json.loads((SRC / "measure/table_outline.json").read_text())
z = layout["table"]["plane"]["height"]
FR, FL, NR = (np.array(c[k] + [z]) for k in ("far_right", "far_left", "near_right"))
CLICKS = {0: dict(far=[(100, 235), (300, 234), (430, 232)], right=[(470, 300), (497, 350), (515, 395)], corner=(440, 232)),
          521: dict(far=[(150, 338), (300, 335), (450, 333)], right=[(484, 367), (500, 400)], corner=(468, 333))}


def camera(f, p):
    cam = wrist_cam(episode, station, wrist, "right", f, fix=False)
    X = np.eye(4)
    X[:3, :3] = cv2.Rodrigues(np.asarray(p, float))[0]
    return cam.moved(cam.T_station_cam @ X)


def residuals(p):
    r = []
    for f, o in CLICKS.items():
        cam = camera(f, p)
        for key, (a, b) in (("far", (FR, FL)), ("right", (FR, NR))):
            (ua, ub), _ = cam.project(np.array([a, b]))
            n = np.array([-(ub - ua)[1], (ub - ua)[0]])
            n /= np.linalg.norm(n)
            r += [(np.array(q) - ua) @ n for q in o[key]]
        r += list(np.array(o["corner"]) - cam.project(FR)[0])
    return np.array(r)


s = least_squares(residuals, np.zeros(3))
print("before", np.abs(residuals(np.zeros(3))).mean().round(2), "px; after", np.abs(s.fun).mean().round(2), "px")
print("RIGHT_WRIST_FIX_DEG =", tuple(np.degrees(s.x).round(3).tolist()), "residuals", s.fun.round(1).tolist())
