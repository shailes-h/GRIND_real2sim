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
        self.q = self.q + self.delta()
        return self.q

    def delta(self) -> torch.Tensor:
        """Advance one policy step; returns the (n, 6) change of the right arm's joint targets."""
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
        # come down off centre (on the port's rim, or about to): back up and align again
        on_rim = (self.phase == INSERT) & (lateral > 1.5 * ALIGNED) & (s["rel"][:, 2] > env.top_z - 0.001)
        self.phase = torch.where(on_rim, torch.full_like(self.phase, ALIGN), self.phase)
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
        return torch.where(hold, torch.zeros_like(dq), dq)


def _dls(J: torch.Tensor, twist: torch.Tensor) -> torch.Tensor:
    """Damped least squares: (n, 6) joint change for (n, m, 1) twists, J (n, m, 6)."""
    eye = torch.eye(J.shape[1], device=J.device)
    return (J.transpose(1, 2) @ torch.linalg.solve(J @ J.transpose(1, 2) + 1e-4 * eye, twist))[:, :, 0]


def _clip(x: torch.Tensor, limit: float) -> torch.Tensor:
    return x * torch.clamp(limit / x.norm(dim=1, keepdim=True).clamp(min=1e-9), max=1.0)


# ----- the whole task, scripted ---------------------------------------------------------------------------------

PRE_GRASP = 0.04               # m, the right flange's approach starts this far back along its own axis
PRESS = 0.10                   # m, the left hold target below the hub's top.  The pull tips the hub about its far
#                                end: the press, nearer that end than the plug, must be ~2x the plug's retention
#                                (the ground truth's left commands were 0.13 rad past the arm on joint 2: ~30 N)
PRESS_LIGHT = 0.015            # m, the same while the right arm is not pulling
HOLD_SHIFT = 0.03              # m along the hub toward the plug from where the ground truth held it
PULL_HEIGHT = 0.20             # m along the plug's axis ahead of the grasp: the pull's goal, which moves with the plug
FREE_GAIN, FREE_STEP, FREE_TURN = 0.3, 0.006, 0.05     # free-space moves: of the error per step, m, rad per step
AT_GOAL, AT_GOAL_TURN = 0.005, 0.06                     # m, rad: close enough to close the gripper
ON_APPROACH = 0.005            # m from the approach line: go in rather than to its start
HELD = 0.12                    # measured right opening below which, commanded closed, it holds the plug
HELD_DISTANCE = 0.05           # m, tool centre point to plug body centre while the fingers are closed on it
LEFT_OFF = 0.01                # m, left tool centre point off its press point (sideways): approach from above
NEAR = 0.04                    # m, pre-poses this far back from the hold and the grasp
REACH_BACK = 0.10              # m: the joint-space reach ends where the ground truth was this far from its hold/grasp
CARTESIAN, CARTESIAN_TURN = 0.16, 1.2      # m, rad: within this of its pre-pose an arm moves in Cartesian space
JOINT_GAIN = 0.15              # of the joint error per step, in joint space
PAD_CENTRE = 0.136             # m from the flange along its axis: the middle of the fingertips' contact faces
APPROACH_OPENING = 0.45        # right gripper while it goes in (41 mm; fully open, the fingers catch the hub's top)
PRESSED_STEPS = 15             # the left has pressed this long before the right pulls
LIFTED = 0.03                  # m: the hub has come up with the plug; put it back down before pulling on
CONTACT_STEP = 0.0015          # m per step for the last centimetres onto the hub and the plug
REACH, GRASP, CLOSE, PULL, INSERT_PLUG, RELEASE = range(6)


class Plugger:
    """The whole plug_usb task from simulator state, for every copy at once; labels the student's actions.

    Left arm: from above onto the hub's top, in line with the ports and `HOLD_SHIFT` nearer the plug than where
    the ground truth held it, and presses down (hard only while the right arm pulls and inserts).  Right arm: to
    the ground truth's grasp orientation relative to the plug, the plug body centred between the finger pads,
    along its approach axis; closes; once the left arm holds the hub, pulls the plug out along its axis; puts it
    into `port` (`Inserter`); then both grippers open.  Each step it decides from the state alone (plus the inserter's align/insert phase),
    so it can take over any state the student reaches.  `act()` returns actions in the policy's action space.

    Far from its goal an arm moves in joint space to the ground truth's joint angles just before it held the hub or
    grasped the plug (`REACH_BACK` farther back): that keeps the wrist on the ground truth's side of its joint limits
    (a Cartesian move from the start pose would turn the wrist the short way, into its limit).  Near the goal
    it moves in Cartesian space, which absorbs where the hub really is.

    Goals are tracked by where the joint *targets* put the flange (actual pose plus Jacobian x servo lag), so a
    goal inside the hub (the left press) or behind the plug's retention (the pull) builds force instead of
    winding the targets up.
    """

    def __init__(self, env, replay: dict, port: int | None = None):
        from isaaclab.utils.math import quat_conjugate, quat_apply, quat_mul
        self.env = env
        frames = replay["frames"]
        out_k = next(k for k, f in enumerate(frames) if f["out"])
        grasp_k = next(k for k in range(out_k) if frames[k]["grippers"][1] < 0.3)
        pose = torch.tensor(frames[grasp_k]["in_hub"], dtype=torch.float32, device=env.device)   # (3, 7)
        dev = env.device
        self.left_q = pose[0, 3:]
        tcp = pose[0, :3] + quat_apply(pose[0:1, 3:], self.tcp_offset(env)[None])[0]
        # in line with the ports (y), which the pull would otherwise roll the hub about
        self.press_point = torch.tensor([float(tcp[0]) + HOLD_SHIFT, float(pose[2, 1]), env.top_z], device=dev)
        self.left_grip = 0.0              # closed: the fingertips press flat on the hub's top
        # the grasp: the ground truth's gripper orientation relative to the plug as it held it (half a second
        # after its gripper closed; the plug's 8 mm side then lies across the fingers), with the plug body's
        # centre between the finger pads (the ground truth pinched it at the pads' edge, which slips in simulation)
        held_k = next(k for k in range(grasp_k, out_k) if frames[k]["grippers"][1] < 0.05) + 15
        held = torch.tensor(frames[held_k]["in_hub"], dtype=torch.float32, device=dev)
        self.grasp_q = quat_mul(quat_conjugate(held[2:3, 3:]), held[1:2, 3:])[0]                  # plug frame
        pad = torch.tensor([0.0, 0.0, PAD_CENTRE], device=dev)
        self.grasp_p = env.plug_grip - quat_apply(self.grasp_q[None], pad[None])[0]
        # joint angles of the ground truth before it held the hub (left) and grasped the plug (right)
        state = torch.tensor(env.scene_info["trajectory"]["state"], dtype=torch.float32, device=dev)
        fps = env.scene_info["trajectory"]["fps"]
        poses = torch.tensor([f["in_hub"] for f in frames[:grasp_k]], dtype=torch.float32, device=dev)
        before = [int(torch.nonzero(torch.linalg.norm(poses[:, a, :3] - pose[a, :3], dim=1) > REACH_BACK)[-1, 0])
                  for a in (0, 1)]
        self.reach_q = torch.cat([state[round(frames[before[0]]["t"] * fps), 0:6],
                                  state[round(frames[before[1]]["t"] * fps), 7:13]])
        port = env.scene_info["hub"]["start_port"] if port is None else port
        self.inserter = Inserter(env, port)
        self.phase = torch.full((env.num_envs,), REACH, dtype=torch.long, device=dev)
        self.pressing = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)      # left: since when, and where
        self.anchor = torch.zeros(env.num_envs, 3, device=dev)
        self.pressed = torch.zeros(env.num_envs, dtype=torch.long, device=dev)       # steps pressing
        self.hub_rest_z = float(env.hub.data.default_root_pose.torch[0, 2])
        self.z = torch.tensor([0.0, 0.0, 1.0], device=dev)

    def reset(self, env_ids=None):
        ids = slice(None) if env_ids is None else env_ids
        self.inserter.phase[ids] = ALIGN
        self.pressing[ids] = False
        self.pressed[ids] = 0

    def act(self) -> torch.Tensor:
        from isaaclab.utils.math import quat_apply, quat_box_minus, quat_mul
        env, n = self.env, self.env.num_envs
        s = env.task_state()
        hub_p = env.hub.data.body_pos_w.torch[:, env.hub_body]
        hub_q = env.hub.data.body_quat_w.torch[:, env.hub_body]
        plug_p = env.hub.data.body_pos_w.torch[:, env.plug_body]
        plug_q = env.hub.data.body_quat_w.torch[:, env.plug_body]
        flange_p = env.robot.data.body_pos_w.torch[:, env.flange_ids]
        flange_q = env.robot.data.body_quat_w.torch[:, env.flange_ids]
        opening = env.gripper_opening()
        seated_after_out = env.was_out & s["seated"]

        # left: press the hub down at a point of its top in line with the ports (tool centre point, position only: the
        # ground truth's hold has a wrist joint near its limit, which a turned hub would push past)
        hold_q = quat_mul(hub_q, self.left_q.expand(n, 4))
        hub_z = quat_apply(hub_q, self.z.expand(n, 3))
        point = hub_p + quat_apply(hub_q, self.press_point.expand(n, 3))
        tcp_left = env.tcp()[:, 0] + env.scene.env_origins
        off = tcp_left - point
        height = (off * hub_z).sum(1)
        sideways = torch.linalg.norm(off - height[:, None] * hub_z, dim=1)
        # starts over the point; once down on the hub it keeps pressing unless it slid off the hub
        pressing = (sideways < LEFT_OFF) | (self.pressing & (sideways < 3 * LEFT_OFF) & (height < 0.015) & (height > -0.01))
        # straight down where it started: following the hub sideways would push it along
        start = pressing & ~self.pressing
        self.anchor = torch.where(start[:, None], tcp_left - height[:, None] * hub_z, self.anchor)
        self.pressing = pressing
        # hard only while the right pulls and inserts: a hard press pushes the hub sideways too (the arm is not equally stiff
        # in every direction), and over seconds slides it away
        press = torch.where((self.phase == PULL) | (self.phase == INSERT_PLUG), PRESS, PRESS_LIGHT)[:, None]
        left_goal = torch.where(pressing[:, None], self.anchor - press * hub_z, point + NEAR * hub_z)
        self.pressed = torch.where(pressing, self.pressed + 1, torch.zeros_like(self.pressed))
        left_ready = pressing & (self.pressed > PRESSED_STEPS)
        left_near = (torch.linalg.norm(tcp_left - point - NEAR * hub_z, dim=1) < CARTESIAN) | pressing
        left_near &= quat_box_minus(hold_q, flange_q[:, 0]).norm(dim=1) < CARTESIAN_TURN
        step = torch.where(pressing, CONTACT_STEP, FREE_STEP)[:, None]
        dq_left = self._track(0, left_goal, hold_q, FREE_GAIN, step, FREE_TURN, position_only=True, tcp=True)
        dq_left = torch.where(left_near[:, None], dq_left, JOINT_GAIN * (self.reach_q[:6] - env.targets[:, :6]))

        # right: grasp, pull, insert
        grasp_p = plug_p + quat_apply(plug_q, self.grasp_p.expand(n, 3))
        grasp_q = quat_mul(plug_q, self.grasp_q.expand(n, 4))
        approach = quat_apply(grasp_q, self.z.expand(n, 3))
        pre_p = grasp_p - PRE_GRASP * approach
        to_grasp = flange_p[:, 1] - grasp_p
        along = (to_grasp * -approach).sum(1)
        from_line = torch.linalg.norm(to_grasp + along[:, None] * approach, dim=1)
        turn = quat_box_minus(grasp_q, flange_q[:, 1]).norm(dim=1)
        on_approach = (from_line < ON_APPROACH) & (along > -0.005) & (along < PRE_GRASP + 0.01) & (turn < 0.1)
        at_grasp = (to_grasp.norm(dim=1) < AT_GOAL) & (turn < AT_GOAL_TURN)
        # once the right gripper has started to close at the grasp it keeps closing (it closes over a few steps)
        closing = (env.targets[:, 13] < APPROACH_OPENING - 0.05) & (to_grasp.norm(dim=1) < 0.01)
        held = (env.targets[:, 13] < 0.2) & (opening[:, 1] < HELD) & \
            (torch.linalg.norm(env.tcp()[:, 1] - env.plug_grip_point(), dim=1) < HELD_DISTANCE)
        phase = torch.full_like(self.phase, REACH)
        phase = torch.where(on_approach, torch.full_like(phase, GRASP), phase)
        phase = torch.where((at_grasp & left_ready) | closing, torch.full_like(phase, CLOSE), phase)
        phase = torch.where(held & ~env.was_out, torch.full_like(phase, PULL), phase)
        phase = torch.where(held & env.was_out, torch.full_like(phase, INSERT_PLUG), phase)
        phase = torch.where(seated_after_out, torch.full_like(phase, RELEASE), phase)
        self.inserter.phase = torch.where(phase == INSERT_PLUG, self.inserter.phase, torch.full_like(phase, ALIGN))
        self.phase = phase
        self.info = dict(to_pre=torch.linalg.norm(flange_p[:, 1] - pre_p, dim=1), from_line=from_line, along=along,
                         turn=turn, to_grasp=to_grasp.norm(dim=1), left_sideways=sideways, left_ready=left_ready,
                         held=held)

        # along the plug's own axis (pulling askew jams the shell in the port), from the grasp
        plug_axis = quat_apply(plug_q, self.z.expand(n, 3))
        pull_p, pull_q = grasp_p + PULL_HEIGHT * plug_axis, grasp_q
        # off the approach line down by the plug (a grasp that missed): straight back out along the approach first
        back_out = (phase == REACH) & (along < 0.75 * PRE_GRASP) & (to_grasp.norm(dim=1) < 2 * PRE_GRASP)
        goal_p = torch.where((phase == GRASP)[:, None], grasp_p,
                             torch.where(back_out[:, None], flange_p[:, 1] - 0.03 * approach, pre_p))
        lift = hub_p[:, 2] - env.scene.env_origins[:, 2] - self.hub_rest_z
        pulling = (phase == PULL) & (lift < LIFTED)        # a lifted hub: put it back down first
        lowered = flange_p[:, 1] - lift[:, None] * self.z
        goal_p = torch.where(pulling[:, None], pull_p, torch.where((phase == PULL)[:, None], lowered, goal_p))
        goal_q = torch.where((phase == PULL)[:, None], torch.where(pulling[:, None], pull_q, flange_q[:, 1]), grasp_q)
        slow = (phase == GRASP) | (phase == PULL)
        dq_right = torch.where(slow[:, None], self._track(1, goal_p, goal_q, FREE_GAIN, CONTACT_STEP, FREE_TURN),
                               self._track(1, goal_p, goal_q, FREE_GAIN, FREE_STEP, FREE_TURN))
        right_near = (torch.linalg.norm(flange_p[:, 1] - pre_p, dim=1) < CARTESIAN) & (turn < CARTESIAN_TURN)
        far = (phase == REACH) & ~right_near
        dq_right = torch.where(far[:, None], JOINT_GAIN * (self.reach_q[6:] - env.targets[:, 6:12]), dq_right)
        still = (phase == CLOSE) | (phase == RELEASE) | ((phase == PULL) & ~left_ready)
        dq_right = torch.where(still[:, None], torch.zeros_like(dq_right), dq_right)
        dq_right = torch.where((phase == INSERT_PLUG)[:, None], self.inserter.delta(), dq_right)
        dq_left = torch.where((phase == RELEASE)[:, None], torch.zeros_like(dq_left), dq_left)

        grip_right = torch.where(phase == RELEASE, 1.0, torch.where((phase == REACH) | (phase == GRASP), APPROACH_OPENING, 0.0))
        grip_left = torch.where(phase == RELEASE, 1.0, self.left_grip)
        action = torch.cat([dq_left / env.cfg.action_scale, dq_right / env.cfg.action_scale,
                            env.gripper_action(torch.stack([grip_left.expand(n), grip_right], 1))], 1)
        return action.clamp(-1.0, 1.0)

    @staticmethod
    def tcp_offset(env) -> torch.Tensor:
        return env.flange_T_tcp[:3, 3]

    def _track(self, arm: int, goal_p, goal_q, gain: float, max_step, max_turn: float,
               position_only: bool = False, tcp: bool = False) -> torch.Tensor:
        """(n, 6) joint-target change moving the flange's (`tcp`: the tool centre point's) *target* pose toward
        the goal (world frame); with `position_only` the orientation is left to the least-squares solution (it
        stays near where it is).  `max_step` may be a (n, 1) tensor."""
        from isaaclab.utils.math import quat_apply, quat_box_minus
        env = self.env
        body, cols = env.flange_ids[arm], env.arm_ids[6 * arm:6 * arm + 6]
        J = env.robot.data.body_link_jacobian_w.torch[:, body - 1][:, :, cols].clone()
        p = env.robot.data.body_pos_w.torch[:, body]
        q = env.robot.data.body_quat_w.torch[:, body]
        if tcp:                       # velocity of a point r from the flange: v + w x r
            r = quat_apply(q, self.tcp_offset(env).expand(len(q), 3))
            p = p + r
            J[:, :3] = J[:, :3] - torch.linalg.cross(r[:, :, None].expand(-1, -1, 6), J[:, 3:], dim=1)
        lag = env.targets[:, 6 * arm:6 * arm + 6] - env.robot.data.joint_pos.torch[:, cols]
        err = torch.cat([goal_p - p, quat_box_minus(goal_q, q)], 1) - (J @ lag[:, :, None])[:, :, 0]
        twist = torch.cat([_clip(gain * err[:, :3], max_step), _clip(gain * err[:, 3:], max_turn)], 1)[:, :, None]
        # a joint whose target is at its limit and would go further is left out (its column zeroed), so the
        # others do what they can instead of the motion stalling there
        limits = env.robot.data.soft_joint_pos_limits.torch[:, cols]
        target = env.targets[:, 6 * arm:6 * arm + 6]
        free = torch.ones_like(target, dtype=torch.bool)
        for _ in range(3):
            dq = _dls(J[:, :3] * free[:, None, :], twist[:, :3]) if position_only else _dls(J * free[:, None, :], twist)
            out = ((target + dq > limits[..., 1] - 1e-3) & (dq > 0)) | ((target + dq < limits[..., 0] + 1e-3) & (dq < 0))
            if not (out & free).any():
                break
            free &= ~out
        return dq
