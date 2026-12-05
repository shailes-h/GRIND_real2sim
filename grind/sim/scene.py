"""What is in the station besides the robot: supporting plane, environment and objects, from the scene layout.

Pure Python (no simulator).  Sources:

    runs/scenes/<robot>-<episode>/layout.json            table plane and object poses (`grind.scene.layout`)
    runs/scenes/<robot>-<episode>/environment/           optional: environment.usda (static colliders, lights) and
                                                         head_camera_shading.npy (see `grind.sim.cameras`)
    <object run>/attempts/<attempt>/simulator-00N/       the object's simulator bundle: physx.usda (rigid body,
                                                         convex collision pieces, mass, friction) and
                                                         collision_meshes.json (the same pieces as vertex lists)
    scenes/<robot>/<episode>/replay.json                 optional, tracked: corrections of the layout and of the
                                                         robot calibration made for the replay, each with its
                                                         evidence:
        {"robot": {"right_base_shift_mm": [dx, dy, dz],  moves the right arm in the station frame
                   "evidence": "..."},
         "objects": {"tin": {"shift_mm": [dx, dy],       moves the initial pose in the station frame
                             "yaw_deg": 180,             turns it about the vertical through the model origin
                             "model_rotation_deg": [rx, ry, rz],   turns the model about its own origin first
                             "lift_mm": 2.0,                       (x, then y, then z), then raises it
                             "evidence": "..."}}}

Object poses are those of the model origin in the station frame.  The final pose in the layout is where the real
object ended; it is ground truth for scoring and is never used to place anything.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from ..scene.spec import ROOT, scene_dir

TABLE = "table"


def pose_matrix(position, quaternion_wxyz) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_quat(quaternion_wxyz, scalar_first=True).as_matrix()
    T[:3, 3] = position
    return T


def simulator_bundle(run: str, attempt: str) -> Path:
    """The newest simulator bundle of an object model that passed its rigid-body validation."""
    for bundle in sorted((ROOT / run / "attempts" / attempt).glob("simulator-*"), reverse=True):
        report = bundle / "rigid_validation.json"
        if report.exists() and json.loads(report.read_text()).get("ok") is True:
            return bundle
    raise FileNotFoundError(f"no validated simulator bundle in {run}/attempts/{attempt}")


@dataclass(frozen=True)
class SceneObject:
    name: str
    bundle: Path
    initial: np.ndarray             # 4x4 at the first frame (after corrections)
    final: np.ndarray               # 4x4 where the real object ended
    initial_support: str            # TABLE or the name of the object it rests on
    final_support: str
    moved_frame: int | None         # first segmented frame in which the real object has moved
    still_until: int | None         # last segmented frame before it in which it was seen in place
    correction: dict = field(default_factory=dict)

    @property
    def usd(self) -> Path:
        return self.bundle / "physx.usda"

    def collision_pieces(self) -> dict[str, np.ndarray]:
        """Piece name -> (V, 3) vertices of that convex piece in the model frame."""
        return {p["object_name"]: np.array(p["vertices"], float) for p in json.loads((self.bundle / "collision_meshes.json").read_text())}


def corrected(initial: np.ndarray, correction: dict) -> np.ndarray:
    """The layout's initial pose with a replay.json correction applied."""
    T = initial.copy()
    T[:3, :3] = Rotation.from_euler("z", correction.get("yaw_deg", 0.0), degrees=True).as_matrix() @ T[:3, :3] \
        @ Rotation.from_euler("xyz", correction.get("model_rotation_deg", [0.0, 0.0, 0.0]), degrees=True).as_matrix()
    T[:2, 3] += np.array(correction.get("shift_mm", [0.0, 0.0])) / 1000
    T[2, 3] += correction.get("lift_mm", 0.0) / 1000
    return T


@dataclass(frozen=True)
class Scene:
    table_z: float                          # m, height of the supporting plane in the station frame
    objects: tuple[SceneObject, ...] = ()
    environment: Path | None = None         # USD with static colliders and lights; without it a plain slab and lamp
    head_shading: Path | None = None        # (H, W, 3) gain of the head camera on a linear render

    @staticmethod
    def load(uid: str, fixes: dict | None = None) -> "Scene":
        """The scene of episode `uid` (e.g. "bimanual-yam/000826") from its layout; `fixes` are the object
        corrections of a replay.json."""
        folder = scene_dir(uid)
        layout = json.loads((folder / "layout.json").read_text())
        fixes = fixes or {}
        unknown = set(fixes) - {o["name"] for o in layout["objects"]}
        if unknown:
            raise KeyError(f"corrections for objects that are not in the layout: {sorted(unknown)}")
        if any(layout["table"]["plane"]["slope"]):
            raise ValueError("a tilted table plane is not supported")
        objects = []
        for o in layout["objects"]:
            initial = pose_matrix(o["initial"]["position"], o["initial"]["quaternion_wxyz"])
            fix = fixes.get(o["name"], {})
            objects.append(SceneObject(
                o["name"], simulator_bundle(o["run"], o["attempt"]), corrected(initial, fix),
                pose_matrix(o["final"]["position"], o["final"]["quaternion_wxyz"]), o["initial"]["support"],
                o["final"]["support"], o["track"]["moved_frame"], o["track"]["still_until"], fix))
        environment = folder / "environment/environment.usda"
        shading = folder / "environment/head_camera_shading.npy"
        return Scene(layout["table"]["plane"]["height"], tuple(objects), environment if environment.exists() else None,
                     shading if shading.exists() else None)
