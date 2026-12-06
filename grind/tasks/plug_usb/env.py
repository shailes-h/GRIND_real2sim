"""Isaac Lab environment of the plug_usb scene: the bimanual YAM, the table, the USB hub with its cable and plug.

Built from scene.json (`grind.tasks.plug_usb.build`).  Many copies run side by side on the GPU.  The rig, the
ground-truth replay, the curricula and the reward's bookkeeping are `grind.rl.env.TaskEnv`'s; this module is
the task: its objects, its state, its success rule and its reward levels.

Success (the task's definition, same in every use: replay, reward, evaluation): the plug is seated in one of
the hub's USB-A ports and neither gripper holds anything.  Seated: the shell tip within `SEAT_LATERAL` of the
port axis, within `SEAT_DEPTH` of the bottom of its insertion, and the plug axis within `SEAT_TILT` of the
port axis.  When an episode starts with the plug in a port, it must first come out (`was_out`): the shell
tip in no port (more than `IN_PORT_LATERAL` off every port's axis, or more than `OUT_HEIGHT` above the top
face).  Success must hold for `SUCCESS_HOLD` steps with the hub upright, so a plug passing through a seated
pose does not count.

Reward levels (`reward.phase_level`, checked by `check_reward`): reach the plug and pull it out; once out, bring
the shell tip over a port and push it in, aligned; once seated, open both grippers.  Lifting and inserting pay
only while the right gripper holds the plug, so knocking it out earns less than pulling it.

The hub is the workpiece: its start pose is randomised (±5 cm, ±30° at full scale), and arms engaged with it in
a replay state move with it.
"""
from __future__ import annotations

import math
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.utils import configclass
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxRigidBodyCfg

from grind.rl.env import (ACTIONS, CLOCK_OBSERVATIONS, DEMO_FRACTION, FLANGE_T_TCP, GRIPPER_STEP, HISTORY,  # noqa: F401
                          IMAGE_SCALE, PROPRIO, ROBOT_OBSERVATIONS, SUCCESS_HOLD, TaskEnv, TaskEnvCfg, base_cfg,
                          camera_cfgs, load_scene, observation_size, replay_episodes, yaw_quat_xyzw)

from .reward import RELEASED, SUCCESS_LEVEL, phase_level  # noqa: F401  (SUCCESS_LEVEL: `grind.rl.train`)

SEAT_LATERAL = 0.0015          # m
SEAT_DEPTH = 0.003             # m
SEAT_TILT = math.radians(8.0)
OUT_HEIGHT = 0.003             # m, shell tip above the hub's top face
IN_PORT_LATERAL = 0.003        # m, shell tip off a port's axis beyond which it is in no port
UPRIGHT = math.cos(math.radians(20.0))   # hub z axis . world z above this: the hub lies on its base
HELD_DISTANCE = 0.04           # m, right TCP to the plug body's centre (the GT grasp: 15-31 mm) ...
HELD_OPENING = 0.3             # ... and the right gripper closed below this: the plug is in the grasp
CABLE_KP, CABLE_KD = 0.004, 0.0004                 # N m/rad: a soft USB cable's bending stiffness per joint
CABLE_ARMATURE = 1e-5          # kg m^2 per cable hinge: conditions the chain of light bodies
RETENTION_FORCE = 8.0          # N; USB-A specifies 10 N minimum extraction when new, cheap hubs hold less
RETENTION_RANGE = (4.0, 12.0)  # N, randomised per episode
RETENTION_BAND = 0.003         # m above the seated position
RETENTION_LATERAL = 0.001      # m
RETENTION_TILT = math.radians(15.0)
HUB_XY_NOISE = 0.05            # m, half-range of the hub's start position around where it starts (full scale)
HUB_YAW_NOISE = math.radians(30.0)

TASK_OBSERVATIONS = 7 + 3 + 3 + 3 + 3 + 3 + 3       # see `PlugUsbEnv.task_observation`
OBSERVATIONS = ROBOT_OBSERVATIONS + TASK_OBSERVATIONS + CLOCK_OBSERVATIONS     # 76: one step of the teacher's


def hub_cfg(scene: dict) -> ArticulationCfg:
    h = scene["hub"]
    joint_pos = {}
    for k, (a, b) in enumerate(scene["cable"]["start_angles"]):
        joint_pos[f"bend_y_{k}"], joint_pos[f"bend_z_{k}"] = a, b
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Hub",
        spawn=sim_utils.UsdFileCfg(
            usd_path=scene["assets"]["hub_assembly"],
            rigid_props=PhysxRigidBodyCfg(max_depenetration_velocity=0.5, solver_position_iteration_count=32),
            articulation_props=PhysxArticulationCfg(enabled_self_collisions=True, solver_position_iteration_count=32,
                                                    solver_velocity_iteration_count=1),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(h["x"], h["y"], scene["table_z"]), rot=yaw_quat_xyzw(h["yaw"]),
                                                   joint_pos=joint_pos),
        actuators=dict(cable=ImplicitActuatorCfg(joint_names_expr=["bend_.*"], stiffness=CABLE_KP, damping=CABLE_KD)),
    )


@configclass
class PlugUsbEnvCfg(TaskEnvCfg):
    scene_path: str = "runs/live/scenes/plug_usb/scene.json"
    workpiece_xy_noise: float = HUB_XY_NOISE
    workpiece_yaw_noise: float = HUB_YAW_NOISE
    cable_armature: float = CABLE_ARMATURE
    retention_force: float = RETENTION_FORCE
    retention_range: tuple[float, float] | None = RETENTION_RANGE     # None: always `retention_force`
    # replay: from this time (s) until the recorded release, the scripted inserter (`expert.Inserter`) steers the right
    # arm.  The teleoperator found the port by searching around the real hub for ~20 s; the simulated hub is
    # millimetres off, so that search misses.  None: the recording throughout.
    replay_expert_from_s: float | None = None


def make_cfg(scene_path: str, num_envs: int = 16, cameras: bool = False, image_scale: float = IMAGE_SCALE,
             **overrides) -> PlugUsbEnvCfg:
    scene = load_scene(scene_path)
    cfg = PlugUsbEnvCfg()
    if "cable_armature" in overrides:
        cfg.cable_armature = overrides.pop("cable_armature")
    for old, new in (("hub_xy_noise", "workpiece_xy_noise"), ("hub_yaw_noise", "workpiece_yaw_noise")):
        if old in overrides:
            overrides[new] = overrides.pop(old)
    usd_dir = str(Path(scene["assets"]["hub_assembly"]).parent / "robot_usd")
    base_cfg(cfg, scene, scene_path, num_envs, usd_dir, cameras=cameras, image_scale=image_scale, **overrides)
    cfg.scene.hub = hub_cfg(scene)
    cfg.scene.hub.actuators["cable"].armature = cfg.cable_armature
    cfg.observation_space = observation_size(OBSERVATIONS, cfg.history)
    return cfg


class PlugUsbEnv(TaskEnv):
    cfg: PlugUsbEnvCfg
    TASK_ASSETS = ("hub",)
    WORKPIECE, WORKPIECE_BODY = "hub", "hub"
    TASK_FLAGS = ("was_out",)
    TASK_OBSERVATIONS = TASK_OBSERVATIONS

    def __init__(self, cfg: PlugUsbEnvCfg, render_mode: str | None = None, **kwargs):
        import numpy as np

        from .assets import BODY, SHELL, port_pose

        scene = load_scene(cfg.scene_path)          # what the task's methods need, before the base's first reset
        seats = [port_pose(i)[:3, 3] for i in range(scene["hub"]["ports"])]
        self._seats_np, self.top_z, self.seat_z = np.array(seats), scene["hub"]["size"][2], float(seats[0][2])
        self._plug_grip = (0.0, 0.0, SHELL[2] + BODY[2] / 2)                     # body centre, plug frame
        super().__init__(cfg, render_mode, **kwargs)

    @property
    def hub(self):
        return self.scene["hub"]

    @property
    def hub_body(self) -> int:
        return self.workpiece_body

    def _task_tensors(self):
        """Device tensors made on first use (the base's __init__ resets before this class's own __init__ ends)."""
        if not hasattr(self, "seats"):
            self.plug_body = self.hub.body_names.index("plug")
            self.seats = torch.tensor(self._seats_np, dtype=torch.float32, device=self.device)   # (P, 3) hub frame
            self.plug_grip = torch.tensor(self._plug_grip, device=self.device)
            self.retention = torch.full((self.num_envs,), self.cfg.retention_force, device=self.device)

    # ----- geometry -----
    def workpiece_radius(self) -> float:
        size = self.scene_info["hub"]["size"]
        return 0.5 * math.hypot(size[0], size[1])

    def plug_in_hub(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Plug position (N, 3) and its z axis (N, 3) in the hub frame."""
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        self._task_tensors()
        pos = self.hub.data.body_pos_w.torch
        quat = self.hub.data.body_quat_w.torch
        hub_p, hub_q = pos[:, self.hub_body], quat[:, self.hub_body]
        plug_p, plug_q = pos[:, self.plug_body], quat[:, self.plug_body]
        rel = quat_apply_inverse(hub_q, plug_p - hub_p)
        z = torch.zeros_like(rel)
        z[:, 2] = 1.0
        axis = quat_apply_inverse(hub_q, quat_apply(plug_q, z))
        return rel, axis

    def plug_grip_point(self) -> torch.Tensor:
        """(N, 3) the plug body's centre, env frame."""
        from isaaclab.utils.math import quat_apply
        self._task_tensors()
        p = self.hub.data.body_pos_w.torch[:, self.plug_body]
        q = self.hub.data.body_quat_w.torch[:, self.plug_body]
        return p + quat_apply(q, self.plug_grip.expand(len(p), 3)) - self.scene.env_origins

    def poses_in_hub(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions (N, 3, 3) and xyzw quaternions (N, 3, 4) in the hub frame of the left flange, the right
        flange and the plug."""
        from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
        self._task_tensors()
        hub_p = self.hub.data.body_pos_w.torch[:, self.hub_body]
        hub_q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        p = torch.cat([self.robot.data.body_pos_w.torch[:, self.flange_ids],
                       self.hub.data.body_pos_w.torch[:, [self.plug_body]]], 1)
        q = torch.cat([self.robot.data.body_quat_w.torch[:, self.flange_ids],
                       self.hub.data.body_quat_w.torch[:, [self.plug_body]]], 1)
        hq = hub_q[:, None].expand(-1, 3, -1).reshape(-1, 4)
        rel_p = quat_apply_inverse(hq, (p - hub_p[:, None]).reshape(-1, 3)).reshape(-1, 3, 3)
        rel_q = quat_mul(quat_conjugate(hq), q.reshape(-1, 4)).reshape(-1, 3, 4)
        return rel_p, rel_q

    def hub_upright(self) -> torch.Tensor:
        from isaaclab.utils.math import quat_apply
        q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        z = torch.zeros(len(q), 3, device=self.device)
        z[:, 2] = 1.0
        return quat_apply(q, z)[:, 2] > UPRIGHT

    def replay_helper(self, k: int, targets: torch.Tensor) -> torch.Tensor:
        """From `replay_expert_from_s` until the recording opens the right gripper, the right arm's targets come from
        the scripted inserter; after the release, the recording shifted by where the inserter left the arm."""
        if self.cfg.replay_expert_from_s is None:
            return targets
        if not hasattr(self, "_helper"):
            from .expert import Inserter
            action = torch.tensor(self.scene_info["trajectory"]["action"], dtype=torch.float32, device=self.device)
            closed = (action[:, 13] < 0.1).nonzero()[:, 0]                 # the right gripper holds the plug ...
            release = int(closed[-1]) + 1 if len(closed) else len(action)   # ... until the recording opens it
            fps = self.scene_info["trajectory"]["fps"]
            self._helper = dict(expert=Inserter(self, self.scene_info["hub"]["start_port"]), action=action,
                                start=int(self.cfg.replay_expert_from_s * fps), release=release, shift=None)
        h = self._helper
        if k < h["start"]:
            return targets
        if k == h["start"]:
            h["expert"].start(self.targets[:, 6:12])
        if k < h["release"]:
            targets[:, 7:13] = h["expert"].step()
        else:
            if h["shift"] is None:
                h["shift"] = h["expert"].q - h["action"][h["release"], 7:13]
            targets[:, 7:13] += h["shift"]
        return targets

    # ----- the task -----
    def task_state(self) -> dict[str, torch.Tensor]:
        rel, axis = self.plug_in_hub()
        d = rel[:, None, :] - self.seats[None]                                   # (N, P, 3)
        lateral = torch.linalg.norm(d[..., :2], dim=-1)
        port = torch.argmin(lateral, dim=1)
        idx = torch.arange(self.num_envs, device=self.device)
        tilt = torch.acos(torch.clamp(axis[:, 2], -1.0, 1.0))
        depth = d[idx, port, 2]
        seated = (lateral[idx, port] < SEAT_LATERAL) & (depth.abs() < SEAT_DEPTH) & (tilt < SEAT_TILT)
        opening = self.gripper_opening()
        released = (opening > RELEASED).all(1)
        in_port = (lateral[idx, port] < IN_PORT_LATERAL) & (rel[:, 2] < self.top_z + OUT_HEIGHT)
        tcp = self.tcp()
        grip = self.plug_grip_point()
        grip_dist = torch.linalg.norm(grip - tcp[:, 1], dim=1)
        held = (grip_dist < HELD_DISTANCE) & (opening[:, 1] < HELD_OPENING)
        return dict(rel=rel, axis=axis, port=port, lateral=lateral[idx, port], depth=depth, tilt=tilt, seated=seated,
                    out=~in_port, released=released, opening=opening, tcp=tcp, grip=grip, grip_dist=grip_dist, held=held)

    def task_update(self, s: dict):
        self.was_out |= s["out"]

    def task_success_now(self, s: dict) -> torch.Tensor:
        return s["seated"] & s["released"] & self.was_out & self.hub_upright()

    def task_level(self, s: dict) -> torch.Tensor:
        lift = torch.clamp((s["rel"][:, 2] - self.seat_z) / (self.top_z + OUT_HEIGHT - self.seat_z), 0.0, 1.0)
        return phase_level(grip_dist=s["grip_dist"], held=s["held"], lift=lift, lateral=s["lateral"], tilt=s["tilt"],
                           depth=s["depth"], opening=s["opening"], was_out=self.was_out, seated=s["seated"],
                           success=self.success)

    def task_observation(self, s: dict) -> torch.Tensor:
        from isaaclab.utils.math import yaw_quat
        hub_p = self.hub.data.body_pos_w.torch[:, self.hub_body] - self.scene.env_origins
        hub_q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        return torch.cat([hub_p, yaw_quat(hub_q), s["grip"], s["grip"] - s["tcp"][:, 1], s["rel"], s["axis"],
                          torch.stack([s["lateral"] / 0.01, s["depth"] / 0.01, s["out"].float()], 1),
                          torch.stack([s["seated"].float(), s["released"].float(), self.was_out.float()], 1)], 1)

    def task_log(self, s: dict) -> dict[str, torch.Tensor]:
        out, held = self.was_out, s["held"]
        return dict(out=out.float().mean(), seated_after_out=(out & s["seated"]).float().mean(),
                    out_in_grasp=(out & held).float().mean(),
                    # the insertion funnel, share of all envs now: in the grasp and over a port (1 cm), fine-aligned
                    # (1.5 mm, 8 deg), seated and released (success once held)
                    over_port=(out & held & (s["lateral"] < 0.01)).float().mean(),
                    fine_aligned=(out & held & (s["lateral"] < SEAT_LATERAL) & (s["tilt"] < SEAT_TILT)).float().mean(),
                    seated_released=(out & s["seated"] & s["released"]).float().mean())

    def task_milestones(self) -> dict[str, torch.Tensor]:
        return dict(plug_out=self.was_out.clone())

    def task_labels(self) -> list[str]:
        seated = (self.was_out & self.task_state()["seated"]).tolist()
        return ["seated" if s else "out" if o else "in start port" for s, o in zip(seated, self.was_out.tolist())]

    def task_failed(self) -> torch.Tensor:
        return self.hub.data.body_pos_w.torch[:, self.hub_body, 2] < self.scene_info["table_z"] - 0.05

    def task_apply(self):
        """A USB-A receptacle's spring tabs hold a seated plug: while the shell tip is within `RETENTION_BAND` of
        the bottom of a port, centred and upright, the plug is pulled in with `retention_force` and the hub, at the
        port, equally out.  Pulling a plug out therefore lifts the hub unless something holds the hub down."""
        from isaaclab.utils.math import quat_apply
        if self.cfg.retention_force <= 0:
            return
        rel, axis = self.plug_in_hub()
        d = rel[:, None, :] - self.seats[None]
        lateral = torch.linalg.norm(d[..., :2], dim=-1)
        port = torch.argmin(lateral, dim=1)
        idx = torch.arange(self.num_envs, device=self.device)
        depth = d[idx, port, 2]
        tilt = torch.acos(torch.clamp(axis[:, 2], -1.0, 1.0))
        held = (lateral[idx, port] < RETENTION_LATERAL) & (depth < RETENTION_BAND) & (depth > -0.002) & (tilt < RETENTION_TILT)
        hub_q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        down = quat_apply(hub_q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        f = down * (self.retention * held)[:, None]
        tip = self.hub.data.body_pos_w.torch[:, self.plug_body]
        self.hub.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.stack([f, -f], 1), positions=torch.stack([tip, tip], 1),
            body_ids=[self.plug_body, self.hub_body], is_global=True)

    def task_reset(self, env_ids: torch.Tensor):
        self._task_tensors()
        if self.cfg.retention_range is not None:
            lo, hi = self.cfg.retention_range
            self.retention[env_ids] = lo + (hi - lo) * torch.rand(len(env_ids), device=self.device)

ENV = PlugUsbEnv
