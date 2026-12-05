"""Render a finished replay: the recorded link and object poses are put back on the stage frame by frame and the
calibrated cameras photograph them.  No physics runs, so a render costs only the images (and a replay that is
rejected costs none).

Runs inside Isaac Sim (import after `SimulationApp` exists).  Used by `grind.sim.render` and `grind.sim.replay --render`.
"""
from __future__ import annotations

import json
import queue
import threading
import time
from pathlib import Path

import av
import numpy as np
from pxr import Gf, Usd, UsdGeom

from ..calib.camera import Camera
from ..calib.wrist import mounted_camera
from ..robots.sim_urdf import ARMS
from . import station as sim_station
from .cameras import SAMPLES_PER_FRAME, Renderer, add_camera
from .scene import Scene

HEAD = "head_image"
NUDGE = 0.001               # m
FREE_PLANE_Z = -0.02        # m; supporting plane of a robot-only replay, below everything the recorded robots reach


def world_poses(prims: list[Usd.Prim]) -> np.ndarray:
    """(N, 4, 4) world poses of prims as USD has them now."""
    cache = UsdGeom.XformCache()
    return np.array([np.array(cache.GetLocalToWorldTransform(prim)).T for prim in prims])


def add_cameras(stage: Usd.Stage, head_camera: Camera, wrist: dict) -> dict[str, tuple[str, Camera]]:
    """The head camera and both wrist cameras on the stage; wrist cameras are children of the flange link and ride with it."""
    cameras = {HEAD: ("/World/head_camera", head_camera)}
    for arm in ARMS:
        cameras[f"{arm}_image"] = (f"{sim_station.link_prim(stage, f'{arm}_gripper').GetPath()}/wrist_camera", mounted_camera(wrist, arm))
    for path, camera in cameras.values():
        add_camera(stage, path, camera)
    return cameras


class Video:
    """H.264 file written on a thread of its own, so encoding overlaps the next render."""

    def __init__(self, path: Path, fps: int, width: int, height: int):
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=fps, options=dict(crf="16", preset="medium"))
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"
        self.frames: queue.Queue = queue.Queue(maxsize=32)
        self.thread = threading.Thread(target=self._encode, daemon=True)
        self.thread.start()

    def _encode(self):
        while (image := self.frames.get()) is not None:
            self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))
        self.container.mux(self.stream.encode())
        self.container.close()

    def write(self, image: np.ndarray):
        self.frames.put(image)

    def close(self):
        self.frames.put(None)
        self.thread.join()


class Poser:
    """Sets rigid prims to given world poses through one authored transform each (physics is not running)."""

    def __init__(self, stage: Usd.Stage, paths: list[str]):
        cache = UsdGeom.XformCache()
        index = {p: i for i, p in enumerate(paths)}
        self.parent = []            # index of a posed parent, or its fixed world pose
        self.ops = []
        for path in paths:
            prim = stage.GetPrimAtPath(path)
            parent = str(prim.GetParent().GetPath())
            self.parent.append(index[parent] if parent in index else np.array(cache.GetLocalToWorldTransform(prim.GetParent())).T)
            xform = UsdGeom.Xformable(prim)
            xform.ClearXformOpOrder()
            self.ops.append(xform.AddTransformOp())

    def set(self, world: np.ndarray):
        """`world`: (len(paths), 4, 4) poses in the world frame."""
        for i, op in enumerate(self.ops):
            parent = self.parent[i]
            parent_world = world[parent] if isinstance(parent, int) else parent
            op.Set(Gf.Matrix4d(*(np.linalg.inv(parent_world) @ world[i]).T.flatten().tolist()))


def render(out: Path, stage: Usd.Stage, cameras: dict[str, tuple[str, Camera]], scene: Scene, fps: int,
           samples: int = SAMPLES_PER_FRAME) -> dict:
    """Videos and head robot masks of the replay in `out`/replay.npz, written next to it.  Returns timings.

    The cost is the path tracing on the GPU (about proportional to `samples`); posing the stage, reading the images
    back and encoding (on threads of their own) add little.
    """
    run = np.load(out / "replay.npz")
    if "link_poses" not in run.files:
        raise ValueError(f"{out / 'replay.npz'} has no link poses: replay it again with this version of grind.sim.replay")
    steps = run["frame_step"]
    paths = run["link_paths"].tolist() + [sim_station.object_path(item) for item in scene.objects]
    if run["objects"].tolist() != [item.name for item in scene.objects]:
        raise ValueError("the replay's objects are not those of the scene")
    poses = np.concatenate([run["link_poses"], run["object_poses"][steps]], axis=1)
    poser = Poser(stage, paths)
    poser.set(poses[0])

    started = time.time()
    shading = {HEAD: np.load(scene.head_shading)} if scene.head_shading else {}
    renderer = Renderer(cameras, HEAD, scene.environment is not None, shading, samples)
    nudged = poses[0].copy()
    nudged[:, 2, 3] += NUDGE         # images stay black until something on the stage has moved
    poser.set(nudged)
    renderer.capture()
    warm_up = time.time() - started
    videos = {name: Video(out / f"{name}.mp4", fps, camera.width, camera.height) for name, (_, camera) in cameras.items()}
    masks = []
    started = time.time()
    for world in poses:
        poser.set(world)
        images, mask = renderer.capture()
        for name, image in images.items():
            videos[name].write(image)
        masks.append(np.packbits(mask.reshape(-1)))
    rendered = time.time() - started
    for video in videos.values():
        video.close()
    np.savez_compressed(out / "head_mask.npz", shape=np.array(mask.shape), masks=np.array(masks))
    timing = dict(frames=len(poses), samples_per_pixel=samples, warm_up_s=round(warm_up, 1), render_s=round(rendered, 1),
                  encode_tail_s=round(time.time() - started - rendered, 1), s_per_frame=round(rendered / len(poses), 3))
    (out / "render.json").write_text(json.dumps(timing, indent=1))
    return timing
