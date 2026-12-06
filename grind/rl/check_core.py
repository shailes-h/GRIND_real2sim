"""Checks of the task-agnostic RL pieces that need torch but no simulator (run in the Isaac Lab Python; a test).

    $GRIND_LAB_PYTHON -m grind.rl.check_core

  kinematics   torch FK equals the numpy URDF FK; IK reaches poses moved like the workpiece is (5 cm, 30 deg)
  retarget     arms engaged with the workpiece move with it, arms far from it stay
  starts       the start curriculum moves its draws to the frontier between mastered and hopeless
  ramp         the randomisation widens when the edge of the range succeeds about as often as the rest, not before
Prints one line per check; exit status 1 if any fails.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import torch

from grind.robots.urdf import Urdf

from .curriculum import Ramp, StartCurriculum
from .kinematics import Chain, planar_transform
from .retarget import Retargeter, engagement

URDF = Path("runs/live/scenes/plug_usb/assets/robot.urdf")
TCP = ((0.0, -1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.14465), (0.0, 0.0, 0.0, 1.0))


def main() -> int:
    results = []

    def check(name, ok, detail):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)

    torch.manual_seed(0)
    if URDF.exists():
        u = Urdf(URDF)
        chain = Chain(u, "right_gripper")
        q = (torch.rand(200, 6) * 2 - 1)
        err = (chain.fk(q).numpy() - u.fk({n: q[:, i].numpy() for i, n in enumerate(chain.joint_names)})["right_gripper"])
        check("kinematics: torch FK = numpy URDF FK", np.abs(err).max() < 1e-5, f"max {np.abs(err).max():.1e}")
        # a working pose: elbow bent, tool down in front of the arm
        q0 = torch.tensor([[0.0, 1.0, 0.8, -0.3, 0.0, 0.0]]).repeat(500, 1) + 0.1 * torch.randn(500, 6)
        q0 = torch.maximum(torch.minimum(q0, chain.upper), chain.lower)
        move = torch.rand(500, 3) * 2 - 1
        T = planar_transform(0.05 * move[:, 0], 0.05 * move[:, 1], math.radians(30) * move[:, 2], torch.tensor([0.3, -0.25]))
        _, pos, rot = Chain(u, "right_gripper", tip_T_tool=TCP).ik(T @ Chain(u, "right_gripper", tip_T_tool=TCP).fk(q0), q0)
        reach = ((pos < 0.002) & (rot < 0.02)).float().mean()
        check("kinematics: IK reaches workpiece moves", reach > 0.95, f"{reach:.1%} within 2 mm / 0.02 rad")
        chains = [Chain(u, f"{a}_gripper", tip_T_tool=TCP) for a in ("left", "right")]
        rt = Retargeter(chains)
        arms = torch.stack([q0[:4], q0[:4]], 1)
        w = torch.tensor([[1.0, 0.0]] * 4)                       # left engaged, right far
        shift = torch.tensor([[0.03, -0.02, 0.3]] * 4)
        pivot = rt.tcp(arms)[:, 0, :2]
        moved, ok = rt.move(arms, shift, pivot, w)
        before, after = rt.tcp(arms), rt.tcp(moved)
        left_ok = torch.allclose(after[:, 0, :2], before[:, 0, :2] + shift[:, :2], atol=2e-3)   # pivot at its own TCP
        right_still = torch.equal(moved[:, 1], arms[:, 1])
        check("retarget: engaged arm follows, far arm stays", bool(ok.all()) and left_ok and right_still,
              f"left moved {float((after[:, 0, :2] - before[:, 0, :2]).norm(dim=1).mean()) * 1000:.0f} mm, right unchanged {right_still}")
        e = engagement(torch.tensor([[[0.0, 0.0], [0.3, 0.0]]]), torch.zeros(1, 2), 0.1, 0.2)
        check("retarget: engagement 1 near, 0 far", e.tolist() == [[1.0, 0.0]], f"{e.tolist()}")
    else:
        print(f"skip kinematics: no {URDF} (build the plug_usb scene)")

    c = StartCurriculum(2700)
    for _ in range(300):
        k = c.sample(500)
        c.record(k, torch.rand(500) < torch.sigmoid((k.float() / 30 - 60) / 3))
    draws = c.sample(20000).float() / 30
    near = ((draws > 50) & (draws < 68)).float().mean()
    check("starts: draws gather at the frontier", near > 0.4, f"{near:.0%} of starts within 50-68 s (frontier ~54-66 s)")
    r = Ramp(0.4, judge=600)
    for _ in range(50):
        level = torch.full((300,), r.level)
        edge = torch.rand(300) < 0.25
        r.record(level, edge, torch.rand(300) < torch.where(edge, 0.1, 0.6))         # the edge fails: hold still
    held = r.scale == 0.4
    for _ in range(50):
        level = torch.full((300,), r.level)
        r.record(level, torch.rand(300) < 0.25, torch.rand(300) < 0.6)                # the edge copes: widen
    check("ramp: holds while the edge fails, widens when it copes", held and r.scale >= 0.8, f"held {held}, then {r.scale:.1f}")
    print(f"{sum(results)} of {len(results)} checks pass")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
