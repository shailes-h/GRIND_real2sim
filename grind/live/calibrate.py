"""Where the top camera and the right arm are, from a live episode's top depth: no calibration step.

    python -m grind.live.calibrate datasets/live/usb_plug --rig runs/live/rig/rig.json --out runs/live/rig

The arms move through the top camera's view in every recording, and their shape at each frame is known from
the joint angles and the URDF meshes.  Each arm's posed meshes, over a dozen frames where it moved little, are
registered rigidly to the D435 depth points (trimmed point-to-point ICP, camera-facing model points only, from a
coarse-to-fine series of match radii).  The left arm gives the camera pose in the station frame (= left arm
base); the right arm, registered the same way, gives the right base's pose relative to the left.

Writes calibration.json: T_station_top (colour optical frame), the right base offset and yaw (the `YamStation`
correction), the fit residuals, and an overlay image per arm to check by eye.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial import cKDTree

from ..robots.reference import load as load_reference
from ..robots.yam import TOP_CAMERA_LINK, YamStation
from .episode import LiveEpisode

RADII = (0.08, 0.04, 0.02, 0.01, 0.006)   # m, match radius of each ICP stage
POINTS_PER_LINK = 1500


def kabsch(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """4x4 rigid transform T minimising |T a - b|."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, cb - R @ ca
    return T


def still_frames(state: np.ndarray, arm: int, count: int, fps: float) -> np.ndarray:
    """`count` frames spread over the episode where the arm's joints move slowest (depth and joints are read a
    few ms apart), preferring frames whose poses differ."""
    q = state[:, 7 * arm:7 * arm + 6]
    speed = np.linalg.norm(np.gradient(q, axis=0), axis=1) * fps
    picks = []
    for chunk in np.array_split(np.arange(len(q)), count):
        picks.append(chunk[np.argmin(speed[chunk])])
    return np.array(picks)


class ArmModel:
    """Surface samples of one arm's links, posed per frame in the station frame (nominal right base)."""

    def __init__(self, station: YamStation, arm: str, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.station, self.samples = station, {}
        for link in station.robot_links:
            if not link.startswith(arm) or link == TOP_CAMERA_LINK:
                continue
            mesh = station.urdf.meshes[link]
            pts, faces = trimesh.sample.sample_surface(mesh, POINTS_PER_LINK, seed=int(rng.integers(1 << 31)))
            self.samples[link] = (pts, mesh.face_normals[faces])

    def posed(self, state: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        poses = self.station.urdf.fk(self.station.joint_values(state[None]))
        P, N = [], []
        for link, (p, n) in self.samples.items():
            T = poses[link][0]
            P.append(p @ T[:3, :3].T + T[:3, 3])
            N.append(n @ T[:3, :3].T)
        return np.concatenate(P), np.concatenate(N)


def register(model: list[tuple[np.ndarray, np.ndarray]], scenes: list[np.ndarray], T_cam_x: np.ndarray):
    """ICP of posed model samples (one (points, normals) per frame, frame X) to depth points (camera frame)."""
    trees = [cKDTree(s) for s in scenes]
    for radius in RADII:
        for _ in range(15):
            src, dst = [], []
            for (p, n), scene, tree in zip(model, scenes, trees):
                pc = p @ T_cam_x[:3, :3].T + T_cam_x[:3, 3]
                facing = np.einsum("ij,ij->i", n @ T_cam_x[:3, :3].T, pc) < 0
                d, j = tree.query(pc[facing], distance_upper_bound=radius)
                hit = np.isfinite(d)
                src.append(pc[facing][hit])
                dst.append(scene[j[hit]])
            src, dst = np.concatenate(src), np.concatenate(dst)
            step = kabsch(src, dst)
            T_cam_x = step @ T_cam_x
            if np.linalg.norm(step[:3, 3]) < 1e-5 and np.abs(step[:3, :3] - np.eye(3)).max() < 1e-5:
                break
    residual = np.linalg.norm(src - dst, axis=1)
    return T_cam_x, dict(matched=int(len(src)), rms_mm=float(np.sqrt((residual ** 2).mean()) * 1000),
                         median_mm=float(np.median(residual) * 1000))


def overlay(ep: LiveEpisode, frame: int, station: YamStation, arm: str, T_cam_x: np.ndarray, out: Path):
    """The arm's posed meshes drawn half-transparent over the top image."""
    from PIL import Image, ImageDraw
    img = Image.fromarray(ep.colour("top", frame))
    layer = Image.new("RGBA", img.size)
    draw = ImageDraw.Draw(layer)
    for link, mesh in station.posed_meshes(ep.state[frame]).items():
        if not link.startswith(arm):
            continue
        v = mesh.vertices @ T_cam_x[:3, :3].T + T_cam_x[:3, 3]
        uv = ep.project("top", v)
        for f in mesh.faces[::3]:
            draw.polygon([tuple(uv[k]) for k in f], fill=(255, 0, 255, 40))
    Image.alpha_composite(img.convert("RGBA"), layer).convert("RGB").save(out)


def calibrate(ep: LiveEpisode, out: Path, frames_per_arm: int = 12) -> dict:
    station = YamStation()
    T_station_cam = np.array(load_reference()["head"]["camera"]["T_station_cam"])
    result = {}
    T_cam = {}
    for a, arm in enumerate(("left", "right")):
        model = ArmModel(station, arm)
        frames = still_frames(ep.state, a, frames_per_arm, ep.fps)
        posed = [model.posed(ep.state[i]) for i in frames]
        scenes = [ep.points("top", i) for i in frames]
        init = np.linalg.inv(T_station_cam) if arm == "left" else T_cam["left"]
        T_cam[arm], fit = register(posed, scenes, init)
        result[arm] = dict(frames=frames.tolist(), **fit)
        overlay(ep, int(frames[len(frames) // 2]), station, arm, T_cam[arm], out / f"calibration_{arm}.jpg")
    T_station_top = np.linalg.inv(T_cam["left"])
    # transform of the right arm's links in the station frame, relative to the nominal model
    D = T_station_top @ T_cam["right"]
    origin = station.right_base_origin
    yaw = float(np.arctan2(D[1, 0], D[0, 0]))
    tilt = float(np.degrees(np.arccos(np.clip(D[2, 2], -1, 1))))
    offset = D[:3, :3] @ origin + D[:3, 3] - origin
    return dict(T_station_top=T_station_top.round(6).tolist(), right_base_offset=offset.round(5).tolist(),
                right_base_yaw=round(yaw, 5), right_base_tilt_deg=round(tilt, 3), right_links_transform=D.round(6).tolist(),
                fit=result, source=str(ep.root))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--rig", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    cal = calibrate(LiveEpisode(args.dataset, args.rig), args.out)
    (args.out / "calibration.json").write_text(json.dumps(cal, indent=1))
    print(json.dumps({k: v for k, v in cal.items() if k != "right_links_transform"}, indent=1))


if __name__ == "__main__":
    main()
