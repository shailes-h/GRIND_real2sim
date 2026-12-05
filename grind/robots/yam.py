"""The bimanual YAM station: dataset state vector -> URDF joints, link poses and posed meshes.

Station frame = `left_base`, the root of the station URDF (x forward, y to the left arm's left, z up).  The
station model puts the right arm base at y = -0.61 m; recorded rigs mount the arms at other spacings, which
`right_base_offset` (measured by `grind.calib.head`) corrects, together with a small turn of the right arm about the
vertical through its base (`right_base_yaw`).

The dataset state/action vector has 14 values: per arm six joint angles in radians followed by the gripper
opening in [0, 1] (1 = open), left arm first.
"""
from __future__ import annotations

from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh

from .sim_urdf import ARMS, FLANGE_T_TCP, ensure_sim_urdf
from .urdf import Urdf

STATE_DIM = 14
TOP_CAMERA_LINK = "top_camera"        # optical frame of the head camera in the station model (+z forward, +y down)


class YamStation:
    def __init__(self, urdf_path: Path | str | None = None, right_base_offset=(0.0, 0.0, 0.0), right_base_yaw: float = 0.0,
                 right_transform=None):
        self.urdf = Urdf(urdf_path or ensure_sim_urdf())
        # a full 4x4 station-frame transform of the right arm's links (e.g. `grind.live.calibrate`); replaces
        # offset and yaw when given
        self.right_transform = None if right_transform is None else np.asarray(right_transform, float)
        self.right_base_offset = np.asarray(right_base_offset, float)   # m, added to the model's right arm position
        self.right_base_yaw = float(right_base_yaw)                     # rad, turn of the right arm about its base's z
        # the gripper is one mechanism: joint7 drives a finger, joint8 mirrors it through the URDF mimic tag
        self.finger_stroke = self.urdf.joints["left_joint7"].upper

    def joint_values(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """(T, 14) or (14,) dataset states -> URDF joint name -> (T,) values."""
        state = np.atleast_2d(np.asarray(state, float))
        if state.shape[1] != STATE_DIM:
            raise ValueError(f"expected {STATE_DIM} state values per step, got {state.shape[1]}")
        q = {}
        for a, arm in enumerate(ARMS):
            for i in range(6):
                q[f"{arm}_joint{i + 1}"] = state[:, 7 * a + i]
            q[f"{arm}_joint7"] = np.clip(state[:, 7 * a + 6], 0.0, 1.0) * self.finger_stroke
        return q

    def link_poses(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """Link name -> (T, 4, 4) poses in the station frame."""
        poses = self.urdf.fk(self.joint_values(state))
        turn = self.right_base_turn()
        for link, T in poses.items():
            if link.startswith("right_"):
                poses[link] = turn @ T
        return poses

    @cached_property
    def right_base_origin(self) -> np.ndarray:
        """Position of the right arm base in the station model (before any offset)."""
        return self.urdf.fk(self.joint_values(np.zeros(STATE_DIM)))["right_base"][0, :3, 3]

    def right_base_turn(self) -> np.ndarray:
        """4x4 station-frame transform applied to every right-arm link: yaw about the model's right base, then offset."""
        if self.right_transform is not None:
            return self.right_transform
        origin = self.right_base_origin
        c, s = np.cos(self.right_base_yaw), np.sin(self.right_base_yaw)
        D = np.eye(4)
        D[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
        D[:3, 3] = origin - D[:3, :3] @ origin + self.right_base_offset
        return D

    def tcp_poses(self, state: np.ndarray) -> dict[str, np.ndarray]:
        """Arm name -> (T, 4, 4) tool-centre poses in the station frame."""
        poses = self.link_poses(state)
        return {arm: poses[f"{arm}_gripper"] @ FLANGE_T_TCP for arm in ARMS}

    @cached_property
    def robot_links(self) -> list[str]:
        """Links with a visual mesh that belong to the arms (the head camera body is not seen by itself)."""
        return [l for l in self.urdf.meshes if l != TOP_CAMERA_LINK]

    def posed_meshes(self, state: np.ndarray) -> dict[str, trimesh.Trimesh]:
        """Link name -> visual mesh in the station frame, for one state (14,)."""
        poses = self.link_poses(np.asarray(state, float).reshape(1, STATE_DIM))
        out = {}
        for link in self.robot_links:
            m = self.urdf.meshes[link].copy()
            m.apply_transform(poses[link][0])
            out[link] = m
        return out
