"""Move ground-truth states and action references with the workpiece when its pose is randomised.

The workpiece (the object the task happens on, e.g. the USB hub) is turned about the vertical through its own
centre and shifted on the table.  An arm near it (engaged: holding it, or what is in it) must move with it, so
its tool pose is moved the same way and its joints solved by IK; an arm far from it (at the recorded start, or
waiting) stays where the recording had it, as the real robot would.  In between, the arm moves part of the way:
its engagement `w` scales the transform.  Engagement comes from the distance of each tool centre point to the
workpiece in the recording: 1 nearer than `near`, 0 beyond `far`.
"""
from __future__ import annotations

import torch

from .kinematics import Chain, planar_transform

IK_ITERATIONS = 12
IK_POSITION = 0.002            # m: an IK solution further off than this (or than IK_ROTATION) is not used
IK_ROTATION = 0.02             # rad


def engagement(tcp_xy: torch.Tensor, work_xy: torch.Tensor, near: float, far: float) -> torch.Tensor:
    """(K, A) in [0, 1] from tool centre points (K, A, 2) and the workpiece's centre (K, 2), both on the table."""
    d = torch.linalg.norm(tcp_xy - work_xy[:, None], dim=-1)
    return ((far - d) / (far - near)).clamp(0.0, 1.0)


class Retargeter:
    """Planar workpiece transforms applied to arm joint values, one `Chain` per arm (tool = its TCP)."""

    def __init__(self, chains: list[Chain]):
        self.chains = chains

    def tcp(self, q_arms: torch.Tensor) -> torch.Tensor:
        """(n, A, 3) tool centre points of joint values (n, A, dof)."""
        return torch.stack([c.fk(q_arms[:, a])[:, :3, 3] for a, c in enumerate(self.chains)], 1)

    def move(self, q_arms: torch.Tensor, shift: torch.Tensor, pivot: torch.Tensor, w: torch.Tensor,
             iterations: int = IK_ITERATIONS) -> tuple[torch.Tensor, torch.Tensor]:
        """Arm joints (n, A, dof) after moving each tool by the planar transform `shift` (n, 3: dx, dy, dyaw)
        about `pivot` (n, 2), scaled by the engagement `w` (n, A).  Returns the joints and (n,) whether every arm
        reached its moved pose; arms that did not keep their joints."""
        out, ok = q_arms.clone(), torch.ones(len(q_arms), dtype=torch.bool, device=q_arms.device)
        for a, chain in enumerate(self.chains):
            moving = w[:, a] > 0
            if not moving.any():
                continue
            s = shift[moving] * w[moving, a, None]
            T = planar_transform(s[:, 0], s[:, 1], s[:, 2], pivot[moving])
            q0 = q_arms[moving, a]
            q, pos_err, rot_err = chain.ik(T @ chain.fk(q0), q0, iterations=iterations)
            good = (pos_err < IK_POSITION) & (rot_err < IK_ROTATION)
            out[moving, a] = torch.where(good[:, None], q, q0)
            ok[moving] &= good
        return out, ok
