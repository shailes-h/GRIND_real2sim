"""Shared access to the episode, the calibrated cameras and the work folder (run from the repository root)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[5]
sys.path.insert(0, str(ROOT))

from grind.calib import head as head_calib  # noqa: E402
from grind.calib.camera import Camera  # noqa: E402
from grind.data.episode import Episode  # noqa: E402

EP = "000826"
EPISODE_DIR = ROOT / "episodes/bimanual-yam" / EP
CALIB = ROOT / "runs/calib" / f"bimanual-yam-{EP}"
SCENE = ROOT / "runs/scenes" / f"bimanual-yam-{EP}"
OUT = SCENE / "environment"
WORK = OUT / "work"
SRC = Path(__file__).resolve().parents[1]
WORK.mkdir(parents=True, exist_ok=True)


def load():
    episode = Episode(EPISODE_DIR)
    camera, station = head_calib.load(CALIB / "head.json")
    wrist = json.loads((CALIB / "wrist.json").read_text())
    layout = json.loads((SCENE / "layout.json").read_text())
    return episode, camera, station, wrist, layout


def frames(episode: Episode, cam: str) -> np.ndarray:
    """All frames of one camera (T, H, W, 3) uint8, cached as .npy in the work folder."""
    path = WORK / f"frames_{cam}.npy"
    if not path.exists():
        np.save(path, np.stack(episode.frames(cam, range(len(episode)))))
    return np.load(path, mmap_mode="r")


def delayed_state(episode: Episode, frame: float, delay: float) -> np.ndarray:
    """The joint state the image of `frame` shows: the state `delay` frames earlier (linear interpolation)."""
    t = float(np.clip(frame - delay, 0, len(episode) - 1))
    lo = int(np.floor(t))
    hi = min(lo + 1, len(episode) - 1)
    return episode.state[lo] + (t - lo) * (episode.state[hi] - episode.state[lo])


# Rotation (Rodrigues, degrees, in the camera frame) that brings the right wrist camera onto the table outline the
# head camera measured: fitted on clicked table edges of frames 0 and 521 by wrist_fix.py (25 px -> 1.6 px).
RIGHT_WRIST_FIX_DEG = (-4.387, -1.629, 0.283)


def wrist_cam(episode, station, wrist: dict, arm: str, frame: int, fix: bool = True) -> Camera:
    k = wrist[arm]["intrinsics"]
    state = delayed_state(episode, frame, wrist[arm]["correction"]["image_delay_frames"])
    T = station.link_poses(state)[f"{arm}_gripper"][0] @ np.array(wrist[arm]["T_gripper_cam"])
    if arm == "right" and fix:
        import cv2
        X = np.eye(4)
        X[:3, :3] = cv2.Rodrigues(np.radians(RIGHT_WRIST_FIX_DEG))[0]
        T = T @ X
    return Camera(k["width"], k["height"], k["fx"], k["fy"], k["cx"], k["cy"], T, k["k1"])


def rays(camera: Camera, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Pixels (N, 2) -> camera centre (3,) and unit ray directions (N, 3) in the station frame (k1 = 0 assumed)."""
    d = np.concatenate([(np.asarray(uv, float) - [camera.cx, camera.cy]) / [camera.fx, camera.fy], np.ones((len(uv), 1))], 1)
    d = d @ camera.T_station_cam[:3, :3].T
    return camera.T_station_cam[:3, 3], d / np.linalg.norm(d, axis=1, keepdims=True)


def on_plane(camera: Camera, uv: np.ndarray, z: float) -> np.ndarray:
    """Pixels (N, 2) -> points (N, 3) where their rays meet the horizontal plane at height z."""
    c, d = rays(camera, uv)
    s = (z - c[2]) / d[:, 2]
    return c + s[:, None] * d
