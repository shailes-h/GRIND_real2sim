"""Pinhole camera with one radial distortion term, posed in the station frame."""
from __future__ import annotations

import json
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class Camera:
    """OpenCV conventions: optical frame +x right, +y down, +z forward; pixel (0, 0) is the top-left pixel centre."""
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float
    T_station_cam: np.ndarray      # 4x4 pose of the optical frame in the station frame
    k1: float = 0.0                # radial distortion, x_d = x (1 + k1 r^2) in normalised coordinates

    @staticmethod
    def centred(width: int, height: int, focal: float, T_station_cam: np.ndarray) -> "Camera":
        return Camera(width, height, focal, focal, (width - 1) / 2, (height - 1) / 2, np.asarray(T_station_cam, float))

    @property
    def K(self) -> np.ndarray:
        return np.array([[self.fx, 0, self.cx], [0, self.fy, self.cy], [0, 0, 1.0]])

    def to_camera(self, points: np.ndarray) -> np.ndarray:
        """(..., 3) station-frame points -> optical-frame points."""
        R, t = self.T_station_cam[:3, :3], self.T_station_cam[:3, 3]
        return (points - t) @ R

    def project(self, points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(..., 3) station-frame points -> (..., 2) pixels and (...) depth along the optical axis."""
        pc = self.to_camera(np.asarray(points, float))
        z = pc[..., 2]
        xy = pc[..., :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[..., None]
        xy = xy * (1 + self.k1 * (xy ** 2).sum(-1, keepdims=True))
        return xy * [self.fx, self.fy] + [self.cx, self.cy], z

    def moved(self, T_station_cam: np.ndarray) -> "Camera":
        return replace(self, T_station_cam=np.asarray(T_station_cam, float))

    def to_dict(self) -> dict:
        return dict(width=self.width, height=self.height, fx=self.fx, fy=self.fy, cx=self.cx, cy=self.cy, k1=self.k1,
                    T_station_cam=self.T_station_cam.tolist())

    @staticmethod
    def from_dict(d: dict) -> "Camera":
        return Camera(d["width"], d["height"], d["fx"], d["fy"], d["cx"], d["cy"], np.array(d["T_station_cam"]), d["k1"])

    @staticmethod
    def load(path: Path | str, key: str = "camera") -> "Camera":
        return Camera.from_dict(json.loads(Path(path).read_text())[key])
