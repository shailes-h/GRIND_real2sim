"""The plug_usb task reward's phase levels as a pure function of the task state (torch only, no simulator), so
its ordering can be checked on its own (`check_reward`).  `env.PlugUsbEnv._get_rewards` computes the state.

Phases, each paying more than any state of the one before (otherwise the policy settles in the earlier one):
  pull     plug still in its first port: reach, grasp, lift (lifting pays only in the grasp)          0 .. 3
  insert   plug out: in the grasp, over a port, aligned, fine-aligned, down (knocked out: 1 .. 2)    1 .. 11
  seated   plug seated after coming out: each gripper pays as it opens up to the released mark      12 .. 16
  success  the task's success (env module docstring)                                                20
"""
from __future__ import annotations

import math

import torch

REACH_SCALE = 0.03             # m
OVER_SCALE = 0.01              # m, lateral distance scale of "over a port"
FINE_SCALE = 0.0015            # m, ... of "fine-aligned": the port takes the shell only within ~0.6 mm of its axis
TILT_SCALE = math.radians(15.0)
DOWN_SCALE = 0.01              # m, height above the seat
RELEASED = 0.35                # gripper opening above which a gripper counts as released
SEATED_LEVEL = 12.0
SUCCESS_LEVEL = 20.0
PULL_MAX, INSERT_MAX, SEATED_MAX = 3.0, 11.0, 16.0


def phase_level(*, grip_dist: torch.Tensor, held: torch.Tensor, lift: torch.Tensor, lateral: torch.Tensor,
                tilt: torch.Tensor, depth: torch.Tensor, opening: torch.Tensor, was_out: torch.Tensor,
                seated: torch.Tensor, success: torch.Tensor) -> torch.Tensor:
    """(N,) per-step level.  grip_dist: right TCP to the plug (m); held: plug in the right grasp (bool); lift: 0 in
    the first port .. 1 out of it; lateral, depth (above the seat, m), tilt (rad): the plug against its nearest
    port; opening: (N, 2) gripper openings, 1 = open; was_out, seated, success: bool."""
    held = held.float()
    near = 1.0 - torch.tanh(grip_dist / REACH_SCALE)
    pull = near + 2.0 * held * lift
    over = 1.0 - torch.tanh(lateral / OVER_SCALE)
    fine = 1.0 - torch.tanh(lateral / FINE_SCALE)
    aligned = 1.0 - torch.tanh(tilt / TILT_SCALE)
    down = 1.0 - torch.tanh(torch.clamp(depth, min=0.0) / DOWN_SCALE)
    insert = 1.0 + near + held * (2.0 + 2.0 * over * aligned + 2.0 * fine * aligned + 3.0 * fine * aligned * down)
    release = SEATED_LEVEL + 2.0 * (opening / RELEASED).clamp(0, 1).sum(1)
    return torch.where(success, torch.full_like(release, SUCCESS_LEVEL),
                       torch.where(was_out & seated, release, torch.where(was_out, insert, pull)))
