"""Scripted insertion: with the plug held in the right gripper, put it into a port of the hub (simulator state).

Used where the recorded motion cannot do it in simulation: the teleoperator searched for the port by eye for
about 20 s around a hub that, in simulation, is not exactly where it was (the left arm pushes it), so replaying
the recorded joints there misses the port.  From `start` on, the right arm stops following the recording and is
steered, by resolved-rate control on the simulator's Jacobian, to

  ALIGN   the shell tip `HOVER` above the port, the plug axis along the port axis;
  INSERT  then down into the port at `INSERT_SPEED`, still centred and aligned;
  HOLD    then still, until the recording opens the gripper.

After the release the arm follows the recording again, shifted by where the expert left it.  Every quantity is
per environment, so it steers many copies at once.
"""
from __future__ import annotations

import torch

GAIN = 0.2                     # of the remaining error corrected per policy step (30 Hz)
MAX_STEP = 0.003               # m per step of the tool
MAX_TURN = 0.03                # rad per step
HOVER = 0.006                  # m, shell tip above the hub's top face while aligning
ALIGNED = 0.0006               # m, lateral offset under which the plug goes down (play + chamfer: 0.85-0.95 mm)
ALIGNED_TILT = 0.06            # rad
INSERT_SPEED = 0.008           # m/s
FPS = 30.0
ALIGN, INSERT, HOLD = 0, 1, 2


class Inserter:
    def __init__(self, env, port: int | torch.Tensor):
        self.env = env
        n = env.num_envs
        self.port = torch.as_tensor(port, device=env.device).expand(n).clone()
        self.phase = torch.full((n,), ALIGN, dtype=torch.long, device=env.device)
        self.right = env.arm_ids[6:12]
        self.flange = env.flange_ids[1] - 1         # fixed base: Jacobian rows skip the root body
        self.q = None                               # (n, 6) right-arm targets the expert holds

    def start(self, q_right: torch.Tensor):
        self.q = q_right.clone()
        self.phase[:] = ALIGN

    def step(self) -> torch.Tensor:
        """Advance one policy step; returns (n, 6) right-arm joint targets."""
        from isaaclab.utils.math import quat_apply
        env, idx = self.env, torch.arange(self.env.num_envs, device=self.env.device)
        s = env.task_state()
        hub_p = env.hub.data.body_pos_w.torch[:, env.hub_body]
        hub_q = env.hub.data.body_quat_w.torch[:, env.hub_body]
        plug_p = env.hub.data.body_pos_w.torch[:, env.plug_body]
        seat = env.seats[self.port]                                            # hub frame
        lateral, depth = s["lateral"], s["depth"]
        tilt = s["tilt"]
        same_port = s["port"] == self.port
        # phase changes
        go_down = (self.phase == ALIGN) & same_port & (lateral < ALIGNED) & (tilt < ALIGNED_TILT) & \
                  (s["rel"][:, 2] - env.top_z < HOVER + 0.002)
        self.phase = torch.where(go_down, torch.full_like(self.phase, INSERT), self.phase)
        self.phase = torch.where((self.phase == INSERT) & s["seated"], torch.full_like(self.phase, HOLD), self.phase)
        self.phase = torch.where((self.phase == INSERT) & (lateral > 0.002) & (depth > 0.003),
                                 torch.full_like(self.phase, ALIGN), self.phase)
        # where the shell tip should be (hub frame): over the port, or on its way down
        goal = seat.clone()
        hover = env.top_z + HOVER
        goal[:, 2] = torch.where(self.phase == ALIGN, torch.full_like(goal[:, 2], hover), seat[:, 2] - 0.001)
        goal[:, 2] = torch.where(self.phase == HOLD, s["rel"][:, 2], goal[:, 2])
        # in ALIGN, approach from above: do not move sideways while below the hover height and off the port
        low = (self.phase == ALIGN) & (s["rel"][:, 2] < hover - 0.002) & (lateral > 2 * ALIGNED)
        goal[:, :2] = torch.where(low[:, None], s["rel"][:, :2], goal[:, :2])
        err = quat_apply(hub_q, goal - s["rel"])                               # world
        hub_z = quat_apply(hub_q, torch.tensor([0.0, 0.0, 1.0], device=env.device).expand(len(hub_q), 3))
        plug_z = quat_apply(hub_q, s["axis"])
        turn = torch.linalg.cross(plug_z, hub_z)                               # rotates the plug axis onto the port axis
        v = _clip(GAIN * err, MAX_STEP)
        down = self.phase == INSERT                  # push down no faster than INSERT_SPEED
        v[:, 2] = torch.where(down, torch.clamp(v[:, 2], min=-INSERT_SPEED / FPS), v[:, 2])
        w = _clip(GAIN * turn, MAX_TURN)
        # tool twist that moves the shell tip by v while turning by w
        flange_p = env.robot.data.body_pos_w.torch[:, env.flange_ids[1]]
        v_flange = v - torch.linalg.cross(w, plug_p - flange_p)
        J = env.robot.data.body_link_jacobian_w.torch[:, self.flange][:, :, self.right]
        twist = torch.cat([v_flange, w], 1)[:, :, None]
        dq = (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + 1e-4 * torch.eye(6, device=J.device), twist))[:, :, 0]
        hold = (self.phase == HOLD)[:, None]
        self.q = self.q + torch.where(hold, torch.zeros_like(dq), dq)
        return self.q


def _clip(x: torch.Tensor, limit: float) -> torch.Tensor:
    return x * torch.clamp(limit / x.norm(dim=1, keepdim=True).clamp(min=1e-9), max=1.0)
