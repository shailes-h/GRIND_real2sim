"""Calibrated cameras on the simulated station and their RTX renders.

Runs inside Isaac Sim (import after `SimulationApp` exists).
"""
from __future__ import annotations

import carb
import numpy as np
import omni.replicator.core as rep
from pxr import Gf, Usd, UsdGeom

from ..calib.camera import Camera
from .station import ROBOT_LABEL

APERTURE = 20.955                            # horizontal film width of the USD camera; only its ratio to the focal length matters
CV_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])  # OpenCV optical frame (+z forward, +y down) -> USD camera (-z forward, +y up)
SAMPLES_PER_FRAME = 48                       # path-traced samples per pixel, denoised
WARM_UP_FRAMES = 8                           # renders thrown away while materials and textures load


def add_camera(stage: Usd.Stage, path: str, camera: Camera):
    """A USD camera with the intrinsics of `camera`; `camera.T_station_cam` is its pose in the frame of the parent prim."""
    centred = abs(camera.cx - (camera.width - 1) / 2) < 0.5 and abs(camera.cy - (camera.height - 1) / 2) < 0.5
    if not centred or camera.k1 != 0.0 or abs(camera.fx / camera.fy - 1) > 1e-6:
        raise ValueError("only centred, undistorted cameras with square pixels are rendered")
    prim = UsdGeom.Camera.Define(stage, path)
    prim.CreateHorizontalApertureAttr(APERTURE)
    prim.CreateVerticalApertureAttr(APERTURE * camera.height / camera.width)
    prim.CreateFocalLengthAttr(camera.fx * APERTURE / camera.width)
    prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 20.0))
    prim.AddTransformOp().Set(Gf.Matrix4d(*(camera.T_station_cam @ CV_TO_USD).T.flatten().tolist()))


def srgb_to_linear(image: np.ndarray) -> np.ndarray:
    """uint8 sRGB -> float linear light in [0, 1]."""
    x = image.astype(np.float32) / 255
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(light: np.ndarray) -> np.ndarray:
    x = np.clip(light, 0.0, 1.0)
    return np.round(255 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


class Renderer:
    """Path-traced colour images of several cameras and the robot mask of one of them."""

    def __init__(self, cameras: dict[str, tuple[str, Camera]], mask_camera: str, measured_light: bool,
                 shading: dict[str, np.ndarray], samples: int = SAMPLES_PER_FRAME):
        """`cameras`: name -> (camera prim path, Camera).

        `measured_light`: the stage's lights were fitted to the recording for a linear camera response, so the
        renderer's filmic curve and auto exposure are switched off.
        `shading`: camera name -> (H, W, 3) gain applied to that camera's image in linear light (lens shading).
        `samples`: path-traced samples per pixel; the render time is about proportional to it.
        """
        settings = carb.settings.get_settings()
        settings.set("/rtx/rendermode", "PathTracing")
        settings.set("/rtx/pathtracing/spp", samples)
        settings.set("/rtx/pathtracing/totalSpp", samples)
        settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
        if measured_light:
            settings.set("/rtx/post/tonemap/op", 1)
            settings.set("/rtx/post/histogram/enabled", False)
        self.shading = shading
        self.colour = {}
        for name, (path, camera) in cameras.items():
            product = rep.create.render_product(path, (camera.width, camera.height))
            self.colour[name] = rep.AnnotatorRegistry.get_annotator("rgb")
            self.colour[name].attach(product)
            if name == mask_camera:
                self.labels = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
                self.labels.attach(product)
        for _ in range(WARM_UP_FRAMES):
            rep.orchestrator.step(rt_subframes=1, delta_time=0.0)

    def capture(self) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Camera name -> (H, W, 3) uint8 image of the stage as it is now, and the (H, W) bool robot mask."""
        rep.orchestrator.step(rt_subframes=1, delta_time=0.0)
        images = {name: np.ascontiguousarray(np.asarray(a.get_data())[..., :3]) for name, a in self.colour.items()}
        for name, gain in self.shading.items():
            images[name] = linear_to_srgb(srgb_to_linear(images[name]) * gain)
        labels = self.labels.get_data()
        robot = [int(i) for i, classes in labels["info"]["idToLabels"].items() if ROBOT_LABEL in classes.values()]
        return images, np.isin(labels["data"], robot)
