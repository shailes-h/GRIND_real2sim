"""Shared measurement helpers for the 004248 environment: calibrated cameras, plane rectification, robot masks.

Run from the repository root with PYTHONPATH=. (harness python).
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from grind.calib import head as head_calib
from grind.calib.camera import Camera
from grind.calib.silhouette import RobotModel, render
from grind.calib.wrist import wrist_camera
from grind.data.episode import Episode

ROOT = Path(__file__).resolve().parents[4]
EP = "004248"
EPISODE_DIR = ROOT / "episodes/bimanual-yam" / EP
CALIB = ROOT / "runs/calib" / f"bimanual-yam-{EP}"
SCENE_RUN = ROOT / "runs/scenes" / f"bimanual-yam-{EP}"
OUT = SCENE_RUN / "environment"
WRIST_DELAY = 1.2          # frames the wrist image lags the joint state (brief)


class Evidence:
    def __init__(self):
        self.episode = Episode(EPISODE_DIR)
        self.head, self.station = head_calib.load(CALIB / "head.json")
        self.wrist = json.loads((CALIB / "wrist.json").read_text())
        self.layout = json.loads((SCENE_RUN / "layout.json").read_text())
        self.table_z = float(self.layout["table"]["plane"]["height"])
        self._robot = None

    def state_at(self, t: float) -> np.ndarray:
        s = self.episode.state
        t = float(np.clip(t, 0, len(s) - 1))
        lo = int(np.floor(t)); hi = min(lo + 1, len(s) - 1)
        return s[lo] + (t - lo) * (s[hi] - s[lo])

    def wrist_cam(self, arm: str, frame: int) -> Camera:
        return wrist_camera(self.wrist, self.station, self.state_at(frame - WRIST_DELAY), arm)

    def robot_mask(self, cam: Camera, state: np.ndarray, grow: int = 0) -> np.ndarray:
        if self._robot is None:
            self._robot = RobotModel(self.station, cell=0.002)
        m = render(cam, self._robot.triangles(state))
        if grow:
            k = 2 * grow + 1
            m = cv2.dilate(m.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
        return m


def plane_grid(x0, x1, y0, y1, res, z):
    """Station points of a top-down raster: row 0 is x1 (far), column 0 is y1 (left); (H, W, 3)."""
    xs = np.arange(x1, x0, -res) - res / 2
    ys = np.arange(y1, y0, -res) - res / 2
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    return np.stack([X, Y, np.full_like(X, z)], -1)


def sample(cam: Camera, image: np.ndarray, points: np.ndarray, mask: np.ndarray | None = None):
    """Image colours at station points (H, W, 3) and validity (in view, in front, not masked)."""
    uv, z = cam.project(points)
    ok = (z > 0.02) & (uv[..., 0] >= 0) & (uv[..., 0] <= cam.width - 1) & (uv[..., 1] >= 0) & (uv[..., 1] <= cam.height - 1)
    mx, my = uv[..., 0].astype(np.float32), uv[..., 1].astype(np.float32)
    out = cv2.remap(image, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    if mask is not None:
        ok &= cv2.remap(mask.astype(np.uint8), mx, my, cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=1) == 0
    return out, ok


def draw_grid(cam: Camera, image: np.ndarray, z: float, step=0.1, xr=(-0.5, 1.5), yr=(-1.5, 1.0)):
    """Draw the station grid of the plane z on an image (labels in metres)."""
    img = image.copy()
    def line(a, b, col):
        pts = np.linspace(a, b, 60)
        uv, d = cam.project(pts)
        for i in range(len(pts) - 1):
            if d[i] > 0.03 and d[i + 1] > 0.03 and np.abs(uv[i]).max() < 5000 and np.abs(uv[i + 1]).max() < 5000:
                cv2.line(img, tuple(np.round(uv[i]).astype(int)), tuple(np.round(uv[i + 1]).astype(int)), col, 1)
    for x in np.arange(xr[0], xr[1] + 1e-6, step):
        line([x, yr[0], z], [x, yr[1], z], (0, 255, 255))
        for y in np.arange(yr[0], yr[1] + 1e-6, step * 2):
            uv, d = cam.project(np.array([x, y, z]))
            if d > 0.03 and 0 <= uv[0] < cam.width and 0 <= uv[1] < cam.height and abs(round(x / step) % 2) < 1e-6:
                cv2.putText(img, f"{x:.1f},{y:.1f}", tuple(np.round(uv).astype(int)), 0, 0.3, (255, 255, 255), 1)
    for y in np.arange(yr[0], yr[1] + 1e-6, step):
        line([xr[0], y, z], [xr[1], y, z], (255, 0, 255))
    return img
