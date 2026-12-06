"""Batched forward kinematics and damped least-squares inverse kinematics of one serial chain of a URDF, in torch
(GPU or CPU), for thousands of simulated copies at once.

Poses are 4x4 matrices in the URDF root's frame, which is the simulated robot's frame when its root sits at the
env origin unrotated (`grind.tasks.*` spawn it so).
"""
from __future__ import annotations

from pathlib import Path

import torch

from grind.robots.urdf import Urdf


def _axis_angle(axis: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """(n, 3, 3) rotations about one unit axis (3,) by angles (n,) (Rodrigues)."""
    K = torch.zeros(3, 3, dtype=angle.dtype, device=angle.device)
    K[0, 1], K[0, 2], K[1, 0], K[1, 2], K[2, 0], K[2, 1] = -axis[2], axis[1], axis[2], -axis[0], -axis[1], axis[0]
    a = angle[:, None, None]
    return torch.eye(3, dtype=angle.dtype, device=angle.device) + torch.sin(a) * K + (1 - torch.cos(a)) * (K @ K)


def rotation_error(R_goal: torch.Tensor, R: torch.Tensor) -> torch.Tensor:
    """(n, 3) rotation vector (axis * angle) taking R to R_goal, in the root frame."""
    E = R_goal @ R.transpose(1, 2)
    cos = ((E[:, 0, 0] + E[:, 1, 1] + E[:, 2, 2] - 1) / 2).clamp(-1.0, 1.0)
    angle = torch.acos(cos)
    v = torch.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], 1)
    s = torch.sin(angle)
    scale = torch.where(s > 1e-6, angle / (2 * s.clamp(min=1e-6)), torch.full_like(s, 0.5))     # angle in [0, pi]
    return v * scale[:, None]


class Chain:
    """The movable joints from the URDF root to `tip` (a link), optionally times a fixed `tip_T_tool` (4x4)."""

    def __init__(self, urdf: str | Path | Urdf, tip: str, device="cpu", tip_T_tool=None, dtype=torch.float32):
        u = urdf if isinstance(urdf, Urdf) else Urdf(urdf)
        by_child = {j.child: j for j in u.joints.values()}
        joints, link = [], tip
        while link != u.root:
            j = by_child[link]
            joints.append(j)
            link = j.parent
        joints.reverse()
        kw = dict(dtype=dtype, device=device)
        self.device, self.dtype = device, dtype
        # FK = prod over joints of origin_j @ motion_j; consecutive fixed joints fold into the next origin
        self.origins, self.axes, self.joint_names, lower, upper = [], [], [], [], []
        pending = torch.eye(4, **kw)
        for j in joints:
            pending = pending @ torch.tensor(j.origin, **kw)
            if j.type == "fixed":
                continue
            assert j.type in ("revolute", "continuous"), f"{j.name}: only revolute chains ({j.type})"
            self.origins.append(pending)
            self.axes.append(torch.tensor(j.axis, **kw))
            self.joint_names.append(j.name)
            lower.append(j.lower if j.type == "revolute" else -1e9)
            upper.append(j.upper if j.type == "revolute" else 1e9)
            pending = torch.eye(4, **kw)
        tool = torch.eye(4, **kw) if tip_T_tool is None else torch.as_tensor(tip_T_tool, **kw)
        self.tail = pending @ tool
        self.lower, self.upper = torch.tensor(lower, **kw), torch.tensor(upper, **kw)

    @property
    def dof(self) -> int:
        return len(self.joint_names)

    def frames(self, q: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        """Each joint's frame (n, 4, 4) (at its origin, before its motion) and the tool's pose (n, 4, 4)."""
        n = q.shape[0]
        T = torch.eye(4, dtype=q.dtype, device=q.device).expand(n, 4, 4)
        joint_frames = []
        for i in range(self.dof):
            T = T @ self.origins[i]
            joint_frames.append(T)
            M = torch.zeros(n, 4, 4, dtype=q.dtype, device=q.device)
            M[:, :3, :3] = _axis_angle(self.axes[i], q[:, i])
            M[:, 3, 3] = 1.0
            T = T @ M
        return joint_frames, T @ self.tail

    def fk(self, q: torch.Tensor) -> torch.Tensor:
        """(n, dof) joint values -> (n, 4, 4) tool poses."""
        return self.frames(q)[1]

    def jacobian(self, q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Geometric Jacobian (n, 6, dof) (linear rows, then angular) of the tool, and its pose (n, 4, 4)."""
        joint_frames, T = self.frames(q)
        p = T[:, :3, 3]
        cols = []
        for i, F in enumerate(joint_frames):
            z = F[:, :3, :3] @ self.axes[i]
            cols.append(torch.cat([torch.cross(z, p - F[:, :3, 3], dim=1), z], 1))
        return torch.stack(cols, 2), T

    def ik(self, goal: torch.Tensor, q0: torch.Tensor, iterations: int = 12, damping: float = 1e-4,
           max_step: float = 0.3) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Joint values reaching `goal` (n, 4, 4) from `q0` (n, dof) by damped least squares, within the joint
        limits.  Returns q, the position error (m) and the rotation error (rad) left, each (n,)."""
        q = q0.clone()
        eye = torch.eye(6, dtype=q.dtype, device=q.device)
        for _ in range(iterations):
            J, T = self.jacobian(q)
            e = torch.cat([goal[:, :3, 3] - T[:, :3, 3], rotation_error(goal[:, :3, :3], T[:, :3, :3])], 1)
            dq = (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + damping * eye, e[:, :, None]))[:, :, 0]
            dq = dq * torch.clamp(max_step / dq.abs().amax(1, keepdim=True).clamp(min=1e-9), max=1.0)
            q = torch.maximum(torch.minimum(q + dq, self.upper), self.lower)
        T = self.fk(q)
        return q, (goal[:, :3, 3] - T[:, :3, 3]).norm(dim=1), rotation_error(goal[:, :3, :3], T[:, :3, :3]).norm(dim=1)


def planar_transform(dx: torch.Tensor, dy: torch.Tensor, dyaw: torch.Tensor, pivot: torch.Tensor) -> torch.Tensor:
    """(n, 4, 4): turn by `dyaw` about the vertical axis through `pivot` (n, 2) or (2,), then shift by (dx, dy)."""
    n = dx.shape[0]
    c, s = torch.cos(dyaw), torch.sin(dyaw)
    T = torch.eye(4, dtype=dx.dtype, device=dx.device).repeat(n, 1, 1)
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1] = c, -s, s, c
    pivot = pivot.expand(n, 2)
    T[:, 0, 3] = pivot[:, 0] - (c * pivot[:, 0] - s * pivot[:, 1]) + dx
    T[:, 1, 3] = pivot[:, 1] - (s * pivot[:, 0] + c * pivot[:, 1]) + dy
    return T
