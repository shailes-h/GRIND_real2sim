"""One episode of a live recording (`grind.live.record`, lerobot dataset v3) and the rig it was recorded on.

    ep = LiveEpisode("datasets/live/usb_plug", rig="runs/live/rig/rig.json")
    ep.state            (T, 14) joint angles + gripper opening, left arm first (the `YamStation` state vector)
    ep.depth("top", i)  (H, W) metres in the depth sensor's frame, 0 where unknown
    ep.points("top", i) (N, 3) depth points in the camera's colour optical frame
    ep.colour("top", i) (H, W, 3) uint8

Depth is stored as raw sensor units without alignment to colour; the rig's factory intrinsics, depth scale and
depth-to-colour transform (`grind.live.identify --refresh-intrinsics`) turn it into metric points.
"""
from __future__ import annotations

import io
import json
from functools import cached_property
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

CAMERAS = ("top", "left", "right")


class LiveEpisode:
    def __init__(self, root: Path | str, rig: Path | str, episode: int = 0):
        self.root, self.episode = Path(root), episode
        self.rig = json.loads(Path(rig).read_text())
        self.info = json.loads((self.root / "meta/info.json").read_text())
        self.fps = self.info["fps"]
        self.table = pq.read_table(sorted((self.root / "data").glob("chunk-*/file-*.parquet"))[0])
        mask = np.array(self.table["episode_index"].to_pylist()) == episode
        self.rows = np.nonzero(mask)[0]
        self._frames: dict[str, np.ndarray] = {}

    def __len__(self) -> int:
        return len(self.rows)

    def column(self, name: str) -> np.ndarray:
        return np.array(self.table[name].take(self.rows).to_pylist(), float)

    @cached_property
    def state(self) -> np.ndarray:
        return self.column("observation.state_joint_angles")

    @cached_property
    def action(self) -> np.ndarray:
        return self.column("action_joint_angles")

    @cached_property
    def torques(self) -> np.ndarray:
        """(T, 14) measured joint torques, left arm first, same order as `state`."""
        return np.concatenate([self.column("observation.left_torques"), self.column("observation.right_torques")], 1)

    @cached_property
    def time(self) -> np.ndarray:
        return self.column("timestamp").ravel()

    def serial(self, camera: str) -> str:
        if camera == "top":
            return self.rig["top_camera"]
        return next(a["wrist_camera"] for a in self.rig["arms"].values() if a["side"] == camera)

    def lens(self, camera: str) -> dict:
        """Factory colour intrinsics of a camera, with `depth`, `depth_to_color` and `depth_scale_m`."""
        return self.rig["intrinsics"][self.serial(camera)]

    def depth(self, camera: str, i: int) -> np.ndarray:
        cell = self.table[f"observation.images.{camera}_depth"][int(self.rows[i])].as_py()
        raw = np.array(Image.open(io.BytesIO(cell["bytes"])))
        return raw.astype(np.float32) * self.lens(camera)["depth_scale_m"]

    def points(self, camera: str, i: int, stride: int = 2, far: float = 2.0) -> np.ndarray:
        """Depth points of frame i in the colour optical frame (x right, y down, z forward), metres."""
        lens = self.lens(camera)
        d, k = self.depth(camera, i)[::stride, ::stride], lens["depth"]
        v, u = np.mgrid[0:k["height"]:stride, 0:k["width"]:stride]
        ok = (d > 0) & (d < far)
        z = d[ok]
        p = np.stack([(u[ok] - k["cx"]) / k["fx"] * z, (v[ok] - k["cy"]) / k["fy"] * z, z], 1)
        T = np.array(lens["depth_to_color"])
        return p @ T[:3, :3].T + T[:3, 3]

    def colour(self, camera: str, i: int) -> np.ndarray:
        if camera not in self._frames:
            import av
            path = self.root / f"videos/observation.images.{camera}/chunk-000/file-000.mp4"
            with av.open(str(path)) as f:
                self._frames[camera] = np.stack([fr.to_ndarray(format="rgb24") for fr in f.decode(video=0)])
        return self._frames[camera][int(self.rows[i])]

    def project(self, camera: str, points: np.ndarray) -> np.ndarray:
        """(N, 3) points in the colour optical frame -> (N, 2) pixels (no distortion: the D435 colour has none and
        the D405's is under a pixel at the image centre)."""
        k = self.lens(camera)
        return np.stack([points[:, 0] / points[:, 2] * k["fx"] + k["cx"], points[:, 1] / points[:, 2] * k["fy"] + k["cy"]], 1)
