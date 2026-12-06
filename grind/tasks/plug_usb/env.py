"""Isaac Lab environment of the plug_usb scene: the bimanual YAM, the table, the USB hub with its cable and plug.

Built from scene.json (`grind.tasks.plug_usb.build`).  Many copies run side by side on the GPU.

Success (the task's definition, same in every use: replay, reward, evaluation): the plug is seated in one of
the hub's USB-A ports and neither gripper holds anything.  Seated: the shell tip within `SEAT_LATERAL` of the
port axis, within `SEAT_DEPTH` of the bottom of its insertion, and the plug axis within `SEAT_TILT` of the
port axis.  When an episode starts with the plug in a port, it must first come out (`was_out`): the shell
tip in no port (more than `IN_PORT_LATERAL` off every port's axis, or more than `OUT_HEIGHT` above the top
face).  Success must hold for `SUCCESS_HOLD` steps with the hub upright, so a plug passing through a seated
pose does not count.

Control is the real robot's: joint position targets for six joints per arm through a PD servo with the real
gains (gravity is compensated on the real arm and switched off on the simulated links), and a gripper
opening in [0, 1] driving both fingers.  The policy acts at 30 Hz like the recordings, moving each target by
at most `action_scale` (joints) or `GRIPPER_STEP` (openings) per step.

Episodes start at the recorded start (hub pose randomised by `HUB_XY_NOISE`, `HUB_YAW_NOISE`) or, with a
`demo_path`, at a state of the ground-truth replay (`grind.tasks.plug_usb.replay --states`), so every phase of
the task is met from the start of training.  Reward, by phase: reach the plug and pull it out; once out, bring
the shell tip over a port and push it in, aligned; once seated, open both grippers.  Lifting and inserting pay
only while the right gripper holds the plug, so knocking it out earns less than pulling it.  Each later phase earns
more per step than any earlier one; the success state itself earns the most and is kept until the episode
ends (ending the episode at success would make holding on, seated, pay more than letting go), and reaching it
first adds `SUCCESS_BONUS`.

Action prior (APEX, Sood et al. 2025): with a `prior_path`, the targets of a successful ground-truth replay
pull the policy's targets toward the replay's frame the episode is at, after the policy's own step:
target += b PRIOR_PULL (ref - target).  APEX adds the PD term b Kp (ref - q) to the policy's; on step-wise
targets that becomes this spring, which keeps the policy's random exploration near the reference while its
steps still act.  The reference is shifted for the episode's hub pose (one damped least-squares step per arm),
b decays from 1 to 0 over training (`prior_weight`), and an imitation reward, scaled by b, pays for following
it.  With b = 0 the policy acts alone, as on the real robot.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import torch

import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg, AssetBaseCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.sim.converters import UrdfConverterCfg
from isaaclab.utils import configclass
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxArticulationCfg, PhysxCollisionCfg, PhysxRigidBodyCfg

SEAT_LATERAL = 0.0015          # m
SEAT_DEPTH = 0.003             # m
SEAT_TILT = math.radians(8.0)
OUT_HEIGHT = 0.003             # m, shell tip above the hub's top face
IN_PORT_LATERAL = 0.003        # m, shell tip off a port's axis beyond which it is in no port
SUCCESS_HOLD = 15              # policy steps (0.5 s) the success state must last
UPRIGHT = math.cos(math.radians(20.0))   # hub z axis . world z above this: the hub lies on its base
IMITATION_SIGMA = 0.1          # rad, joint error scale of the imitation reward
PRIOR_PULL = 0.5               # share of the gap to the reference the prior closes per step, at full weight
GRIPPER_STEP = 0.15            # opening change per step at |action| = 1: the teleoperator's fastest (0.14 per frame)
HELD_DISTANCE = 0.04           # m, right TCP to the plug body's centre (the GT grasp: 15-31 mm) ...
HELD_OPENING = 0.3             # ... and the right gripper closed below this: the plug is in the grasp
RELEASED = 0.35                # gripper opening above which a gripper counts as released (1 = open; holding the plug: 0.17)

ARM_KP = (80.0, 80.0, 80.0, 10.0, 10.0, 10.0)      # N m/rad, the real controller (i2rt yam_v1.yml)
ARM_KD = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)
ARM_EFFORT = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)  # N m, motor command ranges
# The real gripper is a stiff position servo whose force is capped at 50 N: 0.0056 of the opening (0.5 mm)
# of squeeze already saturates it (`grind.sim.control.CLAMP_MARGIN`).  So: a stiff finger drive capped at 50 N.
FINGER_KP, FINGER_KD, FINGER_FORCE = 1.0e5, 100.0, 50.0   # N/m, N s/m, N
PAD_FRICTION = (1.0, 0.8)      # static, dynamic: knurled flexible-filament fingertips (`grind.sim.control`)
CABLE_KP, CABLE_KD = 0.004, 0.0004                 # N m/rad: a soft USB cable's bending stiffness per joint
CABLE_ARMATURE = 1e-5          # kg m^2 per cable hinge: conditions the chain of light bodies

HUB_XY_NOISE = 0.02            # m, half-range of the hub's start position around the measured one
HUB_YAW_NOISE = math.radians(10.0)
DEMO_FRACTION = 0.5            # of resets that start from a ground-truth replay state (when given)
DEMO_FOCUS = 0.5               # of those, the share started in the insertion window (plug out, not yet reseated)
DRILL_ADVANCE = 0.7            # drill success, in the present window, at which the window reaches back
DRILL_JUDGE = 4096             # drills finished in the present window before it is judged
DRILL_STEP_S = 1.0             # s it reaches back each time
DRILL_EARLIEST_S = 3.0         # s after the replay's plug came out: as far back as drills start
INSERT_WINDOW_S = 20.0         # s after the replay's plug first came out (it was reseated 25 s after)
SUCCESS_BONUS = 10.0
HISTORY = 3                    # past steps each policy sees besides the present one (observations and actions)
# Per-step phase reward levels: pulling pays at most 3, inserting at most 11 (`_get_rewards`); seated must pay more
# than the best insertion step, or hovering aligned just above the port pays more than seating the plug.
SEATED_LEVEL = 12.0
SUCCESS_LEVEL = 20.0
REACH_SCALE = 0.03             # m
RETENTION_FORCE = 8.0          # N; USB-A specifies 10 N minimum extraction when new, cheap hubs hold less
RETENTION_RANGE = (4.0, 12.0)  # N, randomised per episode
RETENTION_BAND = 0.003         # m above the seated position
RETENTION_LATERAL = 0.001      # m
RETENTION_TILT = math.radians(15.0)
BROKEN_SPEED = 20.0            # m/s or rad/s: a copy moving faster than this has blown up and is restarted

FLANGE_T_TCP = ((0.0, -1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.14465), (0.0, 0.0, 0.0, 1.0))


def yaw_quat_xyzw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def load_scene(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def robot_cfg(scene: dict) -> ArticulationCfg:
    start = scene["robot"]["start_state"]
    stroke = scene["robot"]["finger_stroke"]
    joint_pos = {}
    for a, arm in enumerate(("left", "right")):
        for i in range(6):
            joint_pos[f"{arm}_joint{i + 1}"] = start[7 * a + i]
        joint_pos[f"{arm}_joint[78]"] = min(max(start[7 * a + 6], 0.0), 1.0) * stroke
    kp = {f".*_joint{i + 1}": ARM_KP[i] for i in range(6)}
    kd = {f".*_joint{i + 1}": ARM_KD[i] for i in range(6)}
    effort = {f".*_joint{i + 1}": ARM_EFFORT[i] for i in range(6)}
    return ArticulationCfg(
        prim_path="{ENV_REGEX_NS}/Robot",
        spawn=sim_utils.UrdfFileCfg(
            asset_path=scene["robot"]["urdf"],
            usd_dir=str(Path(scene["assets"]["hub_assembly"]).parent / "robot_usd"),
            fix_base=True,
            fix_root_link=True,             # a reduced-coordinate fixed base (else PhysX keeps a floating root held by a joint)
            merge_fixed_joints=False,
            collision_type="Convex Hull",
            joint_drive=UrdfConverterCfg.JointDriveCfg(gains=UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
            rigid_props=PhysxRigidBodyCfg(disable_gravity=True, max_depenetration_velocity=1.0),
            articulation_props=PhysxArticulationCfg(enabled_self_collisions=False, solver_position_iteration_count=16,
                                                    solver_velocity_iteration_count=1),
            collision_props=PhysxCollisionCfg(contact_offset=0.002, rest_offset=0.0),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 0.0), rot=(0.0, 0.0, 0.0, 1.0), joint_pos=joint_pos),
        actuators=dict(
            arm=ImplicitActuatorCfg(joint_names_expr=[".*_joint[1-6]"], stiffness=kp, damping=kd, effort_limit_sim=effort,
                                    velocity_limit_sim=10.0, armature=0.01),
            fingers=ImplicitActuatorCfg(joint_names_expr=[".*_joint[78]"], stiffness=FINGER_KP, damping=FINGER_KD,
                                        effort_limit_sim=FINGER_FORCE, velocity_limit_sim=0.5),
        ),
    )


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
class PlugUsbSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=550.0, color=(1.0, 0.97, 0.92)))


@configclass
class PlugUsbEnvCfg(DirectRLEnvCfg):
    scene_path: str = "runs/live/scenes/plug_usb/scene.json"
    decimation = 8
    episode_length_s = 20.0
    action_space = 14
    observation_space = 1           # set from the scene in `make_cfg`
    state_space = 0
    action_scale = 0.03             # rad per step at |action| = 1 (0.9 rad/s at 30 Hz; the teleop's p99 is 0.4-1.1)
    demo_path: str | None = None    # states.npz of a ground-truth replay: reset states
    demo_fraction: float = DEMO_FRACTION
    hub_xy_noise: float = HUB_XY_NOISE
    hub_yaw_noise: float = HUB_YAW_NOISE
    finger_kp: float = FINGER_KP
    finger_force: float = FINGER_FORCE
    cable_armature: float = CABLE_ARMATURE
    terminate_on_success: bool = False
    retention_force: float = RETENTION_FORCE
    history: int = HISTORY
    retention_range: tuple[float, float] | None = RETENTION_RANGE     # None: always `retention_force`
    prior_path: str | None = None   # states.npz of a successful ground-truth replay: its `targets` are the action prior
    prior_hold: int = 0             # env steps at full prior weight ...
    prior_decay: int = 1            # ... then env steps of cosine decay to 0
    imitation_weight: float = 0.3   # reward per step for following the prior exactly, times its weight
    end_tail: int | None = None     # with demo states: end episodes this many steps after the replay's last frame
    prior_inserter: bool = False    # once the plug is out and held, the right arm's prior is the scripted inserter
    # Insertion drills (with demo states): short episodes that start at the replay's last seconds before the plug
    # was reseated, the right arm's targets jolted so the plug starts off the port; no prior.  The window starts
    # at `drill_window_s` and reaches back `DRILL_STEP_S` at a time, toward just after the pull, whenever drills
    # succeed `DRILL_ADVANCE` of the time (a reverse curriculum).
    drill_fraction: float = 0.0     # of all resets
    drill_window_s: tuple[float, float] = (56.4, 60.0)   # replay clock: plug over the port, going down
    drill_episode_s: float = 8.0     # after the window's end: every drill ends at the same replay time
    drill_noise: float = 0.01       # rad, std of the right arm's target jolt per joint (~5 mm at the plug)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        gravity=(0.0, 0.0, -9.81),
        physics=PhysxCfg(solver_type=1, max_position_iteration_count=32, max_velocity_iteration_count=1,
                         bounce_threshold_velocity=0.2, gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**22,
                         gpu_collision_stack_size=2**27),
    )
    scene: PlugUsbSceneCfg = PlugUsbSceneCfg(num_envs=16, env_spacing=1.5, replicate_physics=True)


IMAGE_NOISE = 0.02             # per-pixel noise of the student's images
IMAGE_GAIN = 0.15              # +- per colour channel, per episode
IMAGE_SHIFT = 0.08             # +- brightness, per episode
IMAGE_SCALE = 0.2              # rendered images are the real 640 x 480 ones scaled by this (128 x 96)


def _pose_xyzw(T) -> tuple[tuple, tuple]:
    from scipy.spatial.transform import Rotation
    import numpy as np
    T = np.asarray(T, float)
    return tuple(T[:3, 3].tolist()), tuple(Rotation.from_matrix(T[:3, :3]).as_quat().tolist())     # scipy: xyzw


def camera_cfgs(scene: dict, scale: float = IMAGE_SCALE) -> dict:
    """The rig's three cameras with their measured poses and intrinsics, rendered at `scale` of their size:
    top (fixed over the table) and one on each wrist (moves with the flange)."""
    from isaaclab.sensors import CameraCfg
    cams = {}
    for name, c in scene["cameras"].items():
        w, h = round(c["width"] * scale), round(c["height"] * scale)
        K = [c["fx"] * scale, 0.0, c["cx"] * scale, 0.0, c["fy"] * scale, c["cy"] * scale, 0.0, 0.0, 1.0]
        if name == "top":
            pos, rot = _pose_xyzw(c["T_station_cam"])
            path = "{ENV_REGEX_NS}/top_rgb"
        else:
            pos, rot = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)      # follows its link: `PlugUsbEnv._move_wrist_cameras`
            path = "{ENV_REGEX_NS}/" + name + "_rgb"
        cams[name] = CameraCfg(prim_path=path, width=w, height=h, data_types=["rgb"], update_period=0.0,
                               spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K, w, h, clipping_range=(0.03, 3.0)),
                               offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"))
    return cams


OBSERVATIONS = 14 + 14 + 14 + 6 + 7 + 3 + 3 + 3 + 3 + 3 + 6       # see `PlugUsbEnv._get_observations`
PROPRIO = 14 + 14 + 14 + 1     # the student's proprioception, one step
ACTIONS = 14


def observation_size(one_step: int, history: int) -> int:
    """The present observation, the last `history` ones and the last `history` actions."""
    return one_step * (history + 1) + ACTIONS * history


def replay_episodes(cfg: PlugUsbEnvCfg, demo_path: str, demo_fraction: float = DEMO_FRACTION) -> PlugUsbEnvCfg:
    """Episodes on the ground-truth replay's clock: some start at its states (`demo_fraction`), all end 5 s after
    its last frame (from the recorded start: ~95 s).  The policy observes that clock."""
    cfg.demo_path, cfg.demo_fraction = demo_path, demo_fraction
    cfg.end_tail = 150
    cfg.episode_length_s = max(cfg.episode_length_s, 100.0)
    return cfg


def make_cfg(scene_path: str, num_envs: int = 16, cameras: bool = False, image_scale: float = IMAGE_SCALE,
             **overrides) -> PlugUsbEnvCfg:
    scene = load_scene(scene_path)
    cfg = PlugUsbEnvCfg()
    cfg.scene_path = scene_path
    cfg.scene.num_envs = num_envs
    cfg.scene.robot = robot_cfg(scene)
    for k in ("finger_kp", "finger_force", "cable_armature"):
        if k in overrides:
            setattr(cfg, k, overrides[k])
    cfg.scene.robot.actuators["fingers"].stiffness = cfg.finger_kp
    cfg.scene.robot.actuators["fingers"].effort_limit_sim = cfg.finger_force
    if "physics_dt" in overrides:             # keep the 30 Hz policy rate
        cfg.sim.dt = overrides.pop("physics_dt")
        cfg.decimation = round(1 / 30 / cfg.sim.dt)
    cfg.scene.hub = hub_cfg(scene)
    cfg.scene.hub.actuators["cable"].armature = cfg.cable_armature
    cfg.scene.table = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/Table",
        spawn=sim_utils.CuboidCfg(size=(0.9, 1.3, 0.04), collision_props=sim_utils.CollisionPropertiesCfg(),
                                  physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=0.4, dynamic_friction=0.35),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.32, 0.2, 0.12))),
        init_state=AssetBaseCfg.InitialStateCfg(pos=(0.35, -0.21, scene["table_z"] - 0.02)),
    )
    if cameras:
        for name, cam in camera_cfgs(scene, image_scale).items():
            setattr(cfg.scene, f"{name}_camera", cam)
    for k, v in overrides.items():
        setattr(cfg, k, v)
    cfg.observation_space = observation_size(OBSERVATIONS, cfg.history)
    return cfg


def _transform(T, device):
    return torch.tensor(T, dtype=torch.float32, device=device)


class PlugUsbEnv(DirectRLEnv):
    cfg: PlugUsbEnvCfg

    def __init__(self, cfg: PlugUsbEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        import numpy as np

        from .assets import BODY, SHELL, port_pose

        self.scene_info = load_scene(cfg.scene_path)
        self.robot: Articulation = self.scene["robot"]
        self.hub: Articulation = self.scene["hub"]
        names = self.robot.joint_names
        self.arm_ids = [names.index(f"{a}_joint{i + 1}") for a in ("left", "right") for i in range(6)]
        self.finger_ids = [[names.index(f"{a}_joint7"), names.index(f"{a}_joint8")] for a in ("left", "right")]
        self.flange_ids = [self.robot.body_names.index(f"{a}_gripper") for a in ("left", "right")]
        self.hub_body = self.hub.body_names.index("hub")
        self.plug_body = self.hub.body_names.index("plug")
        self.stroke = self.scene_info["robot"]["finger_stroke"]
        H = self.scene_info["hub"]["size"][2]
        seats = [port_pose(i)[:3, 3] for i in range(self.scene_info["hub"]["ports"])]
        self.seats = torch.tensor(np.array(seats), dtype=torch.float32, device=self.device)   # (P, 3) hub frame
        self.top_z = H
        self.flange_T_tcp = _transform(FLANGE_T_TCP, self.device)
        self.targets = torch.zeros(self.num_envs, 14, device=self.device)                  # arm q (12) + grippers (2)
        self.was_out = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.success = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self.succeeded = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)        # this episode
        self.retention = torch.full((self.num_envs,), cfg.retention_force, device=self.device)
        self.image_jitter = torch.tensor([1.0, 1.0, 1.0, 0.0], device=self.device).repeat(self.num_envs, 1)
        self.start_state = torch.tensor(self.scene_info["robot"]["start_state"], dtype=torch.float32, device=self.device)
        self.seat_z = float(seats[0][2])
        self.plug_grip = torch.tensor([0.0, 0.0, SHELL[2] + BODY[2] / 2], device=self.device)   # body centre, plug frame
        self.previous_actions = torch.zeros(self.num_envs, 14, device=self.device)
        self.hub_start = torch.zeros(self.num_envs, 3, device=self.device)                  # x, y (env frame), yaw
        self.broken = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._set_pad_friction()
        self.wrist_cameras = {}
        for arm in ("left", "right"):
            if f"{arm}_wrist_camera" in self.scene.keys():
                pos, rot = _pose_xyzw(self.scene_info["cameras"][f"{arm}_wrist"]["T_link_cam"])
                self.wrist_cameras[arm] = (self.robot.body_names.index(f"{arm}_camera"), torch.tensor(pos, device=self.device),
                                           torch.tensor(rot, device=self.device))
        self.demo = None
        if cfg.demo_path:
            d = np.load(cfg.demo_path)
            self.demo = {k: torch.tensor(d[k], dtype=torch.float32, device=self.device) for k in d.files}
            self.demo["was_out"] = self.demo["was_out"].bool()
        self.success_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.prior = None                        # (K, 14) reference targets, frame k = k / 30 s into the replay
        self.ref_k = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.hub_offset = torch.zeros(self.num_envs, 3, device=self.device)     # x, y, yaw from the measured pose
        self.prior_step0 = 0                     # env steps already trained (a resumed run continues the schedule)
        self.beta = 0.0
        self.ref = None                          # this step's reference (N, 14), when the prior acts
        self.inserter = None
        if cfg.prior_path:
            self.prior = torch.tensor(np.load(cfg.prior_path)["targets"], dtype=torch.float32, device=self.device)
            if cfg.prior_inserter:
                from .expert import Inserter
                self.inserter = Inserter(self, self.scene_info["hub"]["start_port"])
            if self.demo is not None:
                assert len(self.prior) == len(self.demo["targets"]), "prior and demo states must be the same replay"
        # the replay's frame each env is at (`ref_k`): the prior's index, and with demo states an episode ends
        # `cfg.end_tail` steps after the replay's last frame, wherever it started
        self.start_k = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self.success_after_pull = 0.0
        self.insert_window = (0, 1)
        if self.demo is not None:
            out_k = int(self.demo["was_out"].nonzero()[0, 0])
            self.insert_window = (out_k, min(out_k + int(INSERT_WINDOW_S * 30), len(self.demo["was_out"])))
        self.drill = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # history: the last `cfg.history` observations and actions, newest first; filled with the first
        # observation (and zero actions) of each episode
        h = self.cfg.history
        self.hist_obs = torch.zeros(self.num_envs, h, OBSERVATIONS, device=self.device)
        self.hist_prop = torch.zeros(self.num_envs, h, PROPRIO, device=self.device)
        self.hist_act = torch.zeros(self.num_envs, h, ACTIONS, device=self.device)
        self.hist_fresh = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        self.last_obs = torch.zeros(self.num_envs, OBSERVATIONS, device=self.device)
        self.last_prop = torch.zeros(self.num_envs, PROPRIO, device=self.device)
        self.end_k = torch.full((self.num_envs,), 2 ** 62, dtype=torch.long, device=self.device)
        self.drill_success = 0.0
        self.drill_window = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)   # window id at start
        self.window_id, self.window_done, self.window_won = 0, 0, 0
        self.drill_k = (int(cfg.drill_window_s[0] * 30), int(cfg.drill_window_s[1] * 30))
        self.drill_earliest = self.insert_window[0] + int(DRILL_EARLIEST_S * 30)
        self.ref_len = len(self.prior) if self.prior is not None else len(self.demo["targets"]) if self.demo is not None else 0

    def _set_pad_friction(self):
        """Fingertip collision shapes get the pads' friction (the imported robot has one default material)."""
        import warp as wp
        view = self.robot.root_view
        counts = [self.robot._physics_sim_view.create_rigid_body_view(path).max_shapes for path in view.link_paths[0]]
        materials = wp.to_torch(view.get_material_properties()).clone()
        for b, path in enumerate(view.link_paths[0]):
            if path.rsplit("/", 1)[-1].endswith(("tip_left", "tip_right")):
                start = sum(counts[:b])
                materials[:, start:start + counts[b], 0] = PAD_FRICTION[0]
                materials[:, start:start + counts[b], 1] = PAD_FRICTION[1]
        ids = torch.arange(self.num_envs, dtype=torch.int32)
        view.set_material_properties(wp.from_torch(materials.contiguous(), dtype=wp.float32), wp.from_torch(ids, dtype=wp.int32))

    # ----- state -----
    def plug_in_hub(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Plug position (N, 3) and its z axis (N, 3) in the hub frame."""
        from isaaclab.utils.math import quat_apply, quat_apply_inverse
        pos = self.hub.data.body_pos_w.torch
        quat = self.hub.data.body_quat_w.torch
        hub_p, hub_q = pos[:, self.hub_body], quat[:, self.hub_body]
        plug_p, plug_q = pos[:, self.plug_body], quat[:, self.plug_body]
        rel = quat_apply_inverse(hub_q, plug_p - hub_p)
        z = torch.zeros_like(rel)
        z[:, 2] = 1.0
        axis = quat_apply_inverse(hub_q, quat_apply(plug_q, z))
        return rel, axis

    def tcp(self) -> torch.Tensor:
        """(N, 2, 3) both tool centre points (between the fingertips), env frame."""
        from isaaclab.utils.math import quat_apply
        p = self.robot.data.body_pos_w.torch[:, self.flange_ids]
        q = self.robot.data.body_quat_w.torch[:, self.flange_ids]
        offset = self.flange_T_tcp[:3, 3].expand(p.shape[0], 2, 3)
        return p + quat_apply(q.reshape(-1, 4), offset.reshape(-1, 3)).reshape(-1, 2, 3) - self.scene.env_origins[:, None]

    def plug_grip_point(self) -> torch.Tensor:
        """(N, 3) the plug body's centre, env frame."""
        from isaaclab.utils.math import quat_apply
        p = self.hub.data.body_pos_w.torch[:, self.plug_body]
        q = self.hub.data.body_quat_w.torch[:, self.plug_body]
        return p + quat_apply(q, self.plug_grip.expand(len(p), 3)) - self.scene.env_origins

    def poses_in_hub(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Positions (N, 3, 3) and xyzw quaternions (N, 3, 4) in the hub frame of the left flange, the right
        flange and the plug."""
        from isaaclab.utils.math import quat_apply_inverse, quat_conjugate, quat_mul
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

    def gripper_opening(self) -> torch.Tensor:
        q = self.robot.data.joint_pos.torch
        return torch.stack([q[:, self.finger_ids[a][0]] for a in range(2)], 1) / self.stroke

    def task_state(self) -> dict[str, torch.Tensor]:
        rel, axis = self.plug_in_hub()
        d = rel[:, None, :] - self.seats[None]                                   # (N, P, 3)
        lateral = torch.linalg.norm(d[..., :2], dim=-1)
        port = torch.argmin(lateral, dim=1)
        idx = torch.arange(self.num_envs, device=self.device)
        tilt = torch.acos(torch.clamp(axis[:, 2], -1.0, 1.0))
        depth = d[idx, port, 2]
        seated = (lateral[idx, port] < SEAT_LATERAL) & (depth.abs() < SEAT_DEPTH) & (tilt < SEAT_TILT)
        released = (self.gripper_opening() > RELEASED).all(1)
        in_port = (lateral[idx, port] < IN_PORT_LATERAL) & (rel[:, 2] < self.top_z + OUT_HEIGHT)
        return dict(rel=rel, axis=axis, port=port, lateral=lateral[idx, port], depth=depth, tilt=tilt, seated=seated,
                    out=~in_port, released=released)

    def hub_upright(self) -> torch.Tensor:
        from isaaclab.utils.math import quat_apply
        q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        z = torch.zeros(len(q), 3, device=self.device)
        z[:, 2] = 1.0
        return quat_apply(q, z)[:, 2] > UPRIGHT

    # ----- action prior -----
    def prior_weight(self) -> float:
        t = self.common_step_counter + self.prior_step0
        if t < self.cfg.prior_hold:
            return 1.0
        x = (t - self.cfg.prior_hold) / max(self.cfg.prior_decay, 1)
        return 0.5 * (1.0 + math.cos(math.pi * x)) if x < 1.0 else 0.0

    def reference(self) -> torch.Tensor:
        """(N, 14) the prior's targets at each env's reference frame, arms shifted for its hub pose: the flange
        displacement the hub's offset implies, mapped to joints by one damped least-squares step."""
        from .expert import _dls
        ref = self.prior[self.ref_k.clamp(max=len(self.prior) - 1)].clone()
        moved = self.hub_offset.abs().sum(1) > 0
        if not moved.any():
            return ref
        c = self.hub.data.default_root_pose.torch[:, :2]                       # the measured hub, env frame
        dx, dy, yaw = self.hub_offset.unbind(1)
        cos, sin = torch.cos(yaw), torch.sin(yaw)
        jac = self.robot.data.body_link_jacobian_w.torch
        for a in range(2):
            p = self.robot.data.body_pos_w.torch[:, self.flange_ids[a], :2] - self.scene.env_origins[:, :2]
            r = p - c
            moved_p = torch.stack([cos * r[:, 0] - sin * r[:, 1], sin * r[:, 0] + cos * r[:, 1]], 1) + c
            twist = torch.zeros(self.num_envs, 6, 1, device=self.device)
            twist[:, :2, 0] = moved_p + torch.stack([dx, dy], 1) - p
            twist[:, 5, 0] = yaw
            cols = self.arm_ids[6 * a:6 * a + 6]
            J = jac[:, self.flange_ids[a] - 1][:, :, cols]                     # fixed base: body b is row b - 1
            ref[:, 6 * a:6 * a + 6] += torch.where(moved[:, None], _dls(J, twist), 0.0)
        if self.inserter is not None:
            self._insertion_prior(ref)
        return ref

    def _insertion_prior(self, ref: torch.Tensor):
        """Where the replay's own insertion (open loop in other copies) seldom works, the reference reacts to the
        plug: out and held, the right arm's reference is its target plus the scripted inserter's next step; seated
        again, both grippers' references open."""
        from .expert import ALIGN
        s = self.task_state()
        grip_dist = torch.linalg.norm(self.plug_grip_point() - self.tcp()[:, 1], dim=1)
        held = (grip_dist < HELD_DISTANCE) & (self.gripper_opening()[:, 1] < HELD_OPENING)
        seated = self.was_out & s["seated"]
        inserting = self.was_out & held & ~seated
        step = self.inserter.delta()
        self.inserter.phase = torch.where(inserting, self.inserter.phase, torch.full_like(self.inserter.phase, ALIGN))
        ref[:, 6:12] = torch.where(inserting[:, None], self.targets[:, 6:12] + step, ref[:, 6:12])
        ref[:, 13] = torch.where(inserting, torch.zeros_like(ref[:, 13]), ref[:, 13])
        ref[:, 12:] = torch.where(seated[:, None], torch.ones_like(ref[:, 12:]), ref[:, 12:])

    # ----- control -----
    def set_targets(self, targets: torch.Tensor):
        """Joint targets (N, 14) in the dataset's state layout: per arm six joints then the gripper opening."""
        self.targets[:, :6], self.targets[:, 6:12] = targets[:, 0:6], targets[:, 7:13]
        self.targets[:, 12], self.targets[:, 13] = targets[:, 6], targets[:, 13]

    def _pre_physics_step(self, actions: torch.Tensor):
        self.actions = torch.nan_to_num(actions).clamp(-1.0, 1.0)
        if self.cfg.history:                   # the observation this action answered, and the action, into history
            self.hist_obs = torch.cat([self.last_obs[:, None], self.hist_obs[:, :-1]], 1)
            self.hist_prop = torch.cat([self.last_prop[:, None], self.hist_prop[:, :-1]], 1)
            self.hist_act = torch.cat([self.actions[:, None], self.hist_act[:, :-1]], 1)
        self.targets[:, :12] += self.cfg.action_scale * self.actions[:, :12]
        limits = self.robot.data.soft_joint_pos_limits.torch[:, self.arm_ids]        # the real arm cannot go further
        self.targets[:, :12] = torch.maximum(torch.minimum(self.targets[:, :12], limits[..., 1]), limits[..., 0])
        self.targets[:, 12:] = (self.targets[:, 12:] + GRIPPER_STEP * self.actions[:, 12:]).clamp(0.0, 1.0)
        self.ref = None
        self.ref_k += 1
        if self.prior is not None:
            self.beta = self.prior_weight()
            if self.beta > 0:
                self.ref = self.reference()
                guided = (~self.drill).float()[:, None]                  # drills go without the prior
                self.targets += self.beta * PRIOR_PULL * guided * (self.ref - self.targets)
                self.targets[:, :12] = torch.maximum(torch.minimum(self.targets[:, :12], limits[..., 1]), limits[..., 0])

    def _move_wrist_cameras(self):
        """The imported robot's links are instance proxies, so a camera cannot be parented to one: put each wrist
        camera at its link's pose (times the measured mount correction) before every physics step."""
        from isaaclab.utils.math import combine_frame_transforms
        for arm, (link, pos, rot) in self.wrist_cameras.items():
            p = self.robot.data.body_pos_w.torch[:, link]
            q = self.robot.data.body_quat_w.torch[:, link]
            cp, cq = combine_frame_transforms(p, q, pos.expand(len(p), 3), rot.expand(len(p), 4))
            self.scene[f"{arm}_wrist_camera"].set_world_poses(cp, cq, convention="ros")

    def _apply_action(self):
        if self.wrist_cameras:
            self._move_wrist_cameras()
        q = self.robot.data.joint_pos.torch.clone()
        q[:, self.arm_ids] = self.targets[:, :12]
        for a in range(2):
            q[:, self.finger_ids[a]] = (self.targets[:, 12 + a].clamp(0, 1) * self.stroke)[:, None]
        self.robot.set_joint_position_target_index(target=q)
        self._apply_retention()

    def _apply_retention(self):
        """A USB-A receptacle's spring tabs hold a seated plug: while the shell tip is within `RETENTION_BAND` of
        the bottom of a port, centred and upright, the plug is pulled in with `retention_force` and the hub, at the
        port, equally out.  Pulling a plug out therefore lifts the hub unless something holds the hub down."""
        from isaaclab.utils.math import quat_apply
        if self.cfg.retention_force <= 0:
            return
        s = self.task_state()
        held = (s["lateral"] < RETENTION_LATERAL) & (s["depth"] < RETENTION_BAND) & (s["depth"] > -0.002) & \
               (s["tilt"] < RETENTION_TILT)
        hub_q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        down = quat_apply(hub_q, torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3))
        f = down * (self.retention * held)[:, None]
        tip = self.hub.data.body_pos_w.torch[:, self.plug_body]
        self.hub.permanent_wrench_composer.set_forces_and_torques_index(
            forces=torch.stack([f, -f], 1), positions=torch.stack([tip, tip], 1),
            body_ids=[self.plug_body, self.hub_body], is_global=True)

    # ----- RL interface -----
    def _get_observations(self) -> dict:
        """Teacher observation (privileged): robot, hub, plug and task progress, all in the env frame."""
        from isaaclab.utils.math import yaw_quat
        s = self.task_state()
        q = self.robot.data.joint_pos.torch
        dq = self.robot.data.joint_vel.torch
        arm_q = torch.cat([q[:, self.arm_ids], self.gripper_opening()], 1)
        arm_dq = torch.cat([dq[:, self.arm_ids], dq[:, [self.finger_ids[0][0], self.finger_ids[1][0]]] / self.stroke], 1)
        tcp = self.tcp()
        hub_p = self.hub.data.body_pos_w.torch[:, self.hub_body] - self.scene.env_origins
        hub_q = self.hub.data.body_quat_w.torch[:, self.hub_body]
        grip = self.plug_grip_point()
        obs = torch.cat([arm_q, 0.1 * arm_dq, self.targets,
                         tcp.reshape(-1, 6), torch.cat([hub_p, yaw_quat(hub_q)], 1),
                         grip, grip - tcp[:, 1], s["rel"], s["axis"],
                         torch.stack([s["lateral"] / 0.01, s["depth"] / 0.01, s["out"].float()], 1),
                         torch.stack([s["seated"].float(), s["released"].float(), self.was_out.float(),
                                      self.episode_length_buf.float() / self.max_episode_length,
                                      self.ref_k.float() / max(self.ref_len, 1),
                                      self.beta * (~self.drill).float()], 1)], 1)
        obs = torch.nan_to_num(obs, 0.0, 0.0, 0.0)                 # a broken copy (see `is_broken`) restarts
        prop = torch.nan_to_num(torch.cat([arm_q, 0.1 * arm_dq, self.targets, self.clock()[:, None]], 1), 0.0, 0.0, 0.0)
        fresh = self.hist_fresh
        if fresh.any():                        # a new episode: its history is its first observation, no actions
            self.hist_obs[fresh] = obs[fresh, None]
            self.hist_prop[fresh] = prop[fresh, None]
            self.hist_act[fresh] = 0.0
            self.hist_fresh[:] = False
        self.last_obs, self.last_prop = obs, prop
        out = {"policy": torch.cat([obs, self.hist_obs.flatten(1), self.hist_act.flatten(1)], 1)}
        if self.wrist_cameras:                 # the student: what the real robot has
            out["proprio"] = torch.cat([prop, self.hist_prop.flatten(1), self.hist_act.flatten(1)], 1)
            for name in ("top", "left_wrist", "right_wrist"):
                out[name] = self._image(name)
        return out

    def clock(self) -> torch.Tensor:
        """(N,) time the robot has had since the task's start, as a share of `episode_s()`: with demo states the
        replay's frame (an episode started mid-replay is that far in), else the episode's own time."""
        if self.ref_len:
            return self.ref_k.float() / self.ref_len
        return self.episode_length_buf.float() / self.max_episode_length

    def episode_s(self) -> float:
        """The time `clock()` divides by, in seconds (the deployed policy's clock runs from the start)."""
        return self.ref_len / 30.0 if self.ref_len else self.cfg.episode_length_s

    def gripper_action(self, opening: torch.Tensor) -> torch.Tensor:
        """(N, 2) gripper actions that move the targets toward these openings as fast as allowed."""
        return ((opening - self.targets[:, 12:]) / GRIPPER_STEP).clamp(-1.0, 1.0)

    def _image(self, name: str) -> torch.Tensor:
        """(N, 3, H, W) in [0, 1], with per-episode colour gains, brightness and per-frame noise (sim-to-real)."""
        rgb = self.scene[f"{name}_camera"].data.output["rgb"]
        rgb = (rgb.torch if hasattr(rgb, "torch") else rgb)[..., :3].float().permute(0, 3, 1, 2) / 255.0
        a = self.image_jitter
        rgb = rgb * a[:, :3, None, None] + a[:, 3:4, None, None]
        return (rgb + IMAGE_NOISE * torch.randn_like(rgb)).clamp(0.0, 1.0)

    def _get_rewards(self) -> torch.Tensor:
        s = self.task_state()
        self.was_out |= s["out"]
        done = s["seated"] & s["released"] & self.was_out & self.hub_upright()
        self.success_steps = torch.where(done, self.success_steps + 1, torch.zeros_like(self.success_steps))
        self.success = self.success_steps >= SUCCESS_HOLD
        grip_dist = torch.linalg.norm(self.plug_grip_point() - self.tcp()[:, 1], dim=1)
        near = 1.0 - torch.tanh(grip_dist / REACH_SCALE)
        held = ((grip_dist < HELD_DISTANCE) & (self.gripper_opening()[:, 1] < HELD_OPENING)).float()
        # phase 1, plug still in its first port: reach it, grasp it and pull it out (lifting pays only in the grasp)
        lift = torch.clamp((s["rel"][:, 2] - self.seat_z) / (self.top_z + OUT_HEIGHT - self.seat_z), 0.0, 1.0)
        pull = near + 2.0 * held * lift
        # phase 2, plug out: in the grasp, shell tip over a port, aligned, then down into it.  A plug knocked out
        # of the grasp earns less than pulling it did (1 + near < 3), so knocking it out never pays.
        # The port takes the shell only within ~0.6 mm of its axis, so a fine term pays for the last millimetre and
        # going down pays only there (a coarse term alone barely changes between 1 mm and 0.3 mm off).
        over = 1.0 - torch.tanh(s["lateral"] / 0.01)
        fine = 1.0 - torch.tanh(s["lateral"] / 0.0015)
        aligned = 1.0 - torch.tanh(s["tilt"] / math.radians(15.0))
        down = 1.0 - torch.tanh(torch.clamp(s["depth"], min=0.0) / 0.01)
        insert = 1.0 + near + held * (2.0 + 2.0 * over * aligned + 2.0 * fine * aligned + 3.0 * fine * aligned * down)
        # phase 3, seated: let go with both grippers, each paying until it counts as released (at most 16 < 20)
        release = SEATED_LEVEL + 2.0 * (self.gripper_opening() / RELEASED).clamp(0, 1).sum(1)
        phase = torch.where(self.success, torch.full_like(release, SUCCESS_LEVEL),
                            torch.where(self.was_out & s["seated"], release, torch.where(self.was_out, insert, pull)))
        first = self.success & ~self.succeeded
        self.succeeded |= self.success
        self.extras["log"] = dict(success=self.success.float().mean(), succeeded=self.succeeded.float().mean(),
                                  out=self.was_out.float().mean(), seated_after_out=(self.was_out & s["seated"]).float().mean(),
                                  out_in_grasp=(self.was_out & (held > 0)).float().mean(),
                                  success_after_pull=torch.tensor(self.success_after_pull, device=self.device),
                                  drill_success=torch.tensor(self.drill_success, device=self.device),
                                  drill_from_s=torch.tensor(self.drill_k[0] / 30.0, device=self.device),
                                  broken=self.broken.float().mean())
        hub_shift = torch.linalg.norm(self.hub.data.body_pos_w.torch[:, self.hub_body, :2] - self.scene.env_origins[:, :2]
                                      - self.hub_start[:, :2], dim=1)
        rate = ((self.actions - self.previous_actions) ** 2).sum(1)
        self.previous_actions = self.actions.clone()
        reward = 0.1 * phase + SUCCESS_BONUS * first.float() - 2.0 * torch.clamp(hub_shift - 0.05, min=0.0) \
            - 0.005 * rate - 0.002 * (self.actions[:, :12] ** 2).sum(1)
        if self.prior is not None:
            self.extras["log"]["prior_weight"] = torch.tensor(self.beta, device=self.device)
        if self.ref is not None:
            err = ((self.robot.data.joint_pos.torch[:, self.arm_ids] - self.ref[:, :12]) ** 2).mean(1)
            reward = reward + self.cfg.imitation_weight * self.beta * torch.exp(-err / IMITATION_SIGMA ** 2) * (~self.drill)
        return torch.where(self.broken, torch.zeros_like(reward), torch.nan_to_num(reward))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        hub_z = self.hub.data.body_pos_w.torch[:, self.hub_body, 2]
        fell = hub_z < self.scene_info["table_z"] - 0.05
        self.broken = self.is_broken()
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        timeout |= self.ref_k >= self.end_k
        return (self.success & self.cfg.terminate_on_success) | fell | self.broken, timeout

    def is_broken(self) -> torch.Tensor:
        """(N,) copies whose simulation has blown up (non-finite or absurdly fast): rare, from violent contacts
        under random exploration; they are restarted and earn nothing for that step."""
        robot_v = self.robot.data.joint_vel.torch[:, self.arm_ids]
        hub_v = self.hub.data.body_lin_vel_w.torch
        state = torch.cat([self.robot.data.joint_pos.torch, robot_v, self.hub.data.body_pos_w.torch.flatten(1),
                           hub_v.flatten(1)], 1)
        return ~torch.isfinite(state).all(1) | (robot_v.abs().amax(1) > BROKEN_SPEED) | \
            (torch.nan_to_num(hub_v, nan=1e9).norm(dim=-1).amax(1) > BROKEN_SPEED)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)
        # recorded start, hub pose randomised
        robot_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        robot_pose[:, :3] += self.scene.env_origins[env_ids]
        hub_pose = self.hub.data.default_root_pose.torch[env_ids].clone()
        shift = (torch.rand(n, 2, device=self.device) * 2 - 1) * self.cfg.hub_xy_noise
        dyaw = (torch.rand(n, device=self.device) * 2 - 1) * self.cfg.hub_yaw_noise
        hub_pose[:, :2] += shift
        hub_pose[:, 3:7] = _yaw_mul(dyaw, hub_pose[:, 3:7])
        robot_q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        hub_q = self.hub.data.default_joint_pos.torch[env_ids].clone()
        start = self.start_state.expand(n, -1)
        targets = torch.zeros(n, 14, device=self.device)
        targets[:, :6], targets[:, 6:12], targets[:, 12], targets[:, 13] = start[:, 0:6], start[:, 7:13], start[:, 6], start[:, 13]
        was_out = torch.zeros(n, dtype=torch.bool, device=self.device)
        offset = torch.cat([shift, dyaw[:, None]], 1)
        ref_k = torch.zeros(n, dtype=torch.long, device=self.device)
        # or a state of the ground-truth replay
        if self.demo is not None:
            pick = torch.rand(n, device=self.device) < self.cfg.demo_fraction
            k = torch.randint(0, len(self.demo["robot_q"]), (n,), device=self.device)
            # half of them in the insertion window: the hardest phase gets the most practice
            focus = torch.randint(self.insert_window[0], self.insert_window[1], (n,), device=self.device)
            k = torch.where(torch.rand(n, device=self.device) < DEMO_FOCUS, focus, k)[pick]
            offset[pick] = 0.0
            ref_k[pick] = k
            robot_q[pick] = self.demo["robot_q"][k]
            hub_q[pick] = self.demo["hub_q"][k]
            hub_pose[pick] = self.demo["hub_pose"][k]
            targets[pick] = self.demo["targets"][k]
            was_out[pick] = self.demo["was_out"][k]
        end_k = torch.full((n,), 2 ** 62, dtype=torch.long, device=self.device)
        if self.ref_len and self.cfg.end_tail is not None:
            end_k[:] = self.ref_len - 1 + self.cfg.end_tail
        # drills: how the last ones went (running mean; reach back when they mostly succeed), then new ones
        was_drill = self.drill[env_ids]
        judged = was_drill & (self.drill_window[env_ids] == self.window_id)     # started in the present window
        if judged.any():
            self.window_done += int(judged.sum())
            self.window_won += int(self.succeeded[env_ids][judged].sum())
            self.drill_success = self.window_won / self.window_done
            if self.window_done >= DRILL_JUDGE:
                if self.drill_success > DRILL_ADVANCE and self.drill_k[0] > self.drill_earliest:
                    self.drill_k = (max(self.drill_k[0] - int(DRILL_STEP_S * 30), self.drill_earliest), self.drill_k[1])
                    self.window_id += 1
                self.window_done = self.window_won = 0
        drill = torch.zeros(n, dtype=torch.bool, device=self.device)
        if self.demo is not None and self.cfg.drill_fraction > 0:
            drill = torch.rand(n, device=self.device) < self.cfg.drill_fraction
            k = torch.randint(self.drill_k[0], self.drill_k[1], (n,), device=self.device)[drill]
            offset[drill] = 0.0
            ref_k[drill] = k
            robot_q[drill] = self.demo["robot_q"][k]
            hub_q[drill] = self.demo["hub_q"][k]
            hub_pose[drill] = self.demo["hub_pose"][k]
            targets[drill] = self.demo["targets"][k]
            targets[drill, 6:12] += self.cfg.drill_noise * torch.randn(len(k), 6, device=self.device)
            was_out[drill] = self.demo["was_out"][k]
            end_k[drill] = self.drill_k[1] + int(self.cfg.drill_episode_s * 30)    # earlier starts get longer
        # episodes that started in the insertion window: how many of them succeeded (running mean, logged)
        ending = (self.start_k[env_ids] >= self.insert_window[0]) & \
                 (self.start_k[env_ids] < self.insert_window[1]) & ~was_drill
        if ending.any():
            rate = self.succeeded[env_ids][ending].float().mean()
            self.success_after_pull = 0.95 * self.success_after_pull + 0.05 * float(rate)
        self.start_k[env_ids] = ref_k
        hub_pose[:, :3] += self.scene.env_origins[env_ids]
        for asset, pose, q in ((self.robot, robot_pose, robot_q), (self.hub, hub_pose, hub_q)):
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
            asset.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.hub_start[env_ids, :2] = hub_pose[:, :2] - self.scene.env_origins[env_ids, :2]
        self.targets[env_ids] = targets
        self.was_out[env_ids] = was_out
        self.hub_offset[env_ids] = offset
        self.ref_k[env_ids] = ref_k
        self.end_k[env_ids] = end_k
        self.drill[env_ids] = drill
        self.drill_window[env_ids] = self.window_id
        self.hist_fresh[env_ids] = True
        self.success_steps[env_ids] = 0
        self.success[env_ids] = False
        self.succeeded[env_ids] = False
        self.previous_actions[env_ids] = 0.0
        self.image_jitter[env_ids, :3] = 1.0 + IMAGE_GAIN * (2 * torch.rand(n, 3, device=self.device) - 1)
        self.image_jitter[env_ids, 3] = IMAGE_SHIFT * (2 * torch.rand(n, device=self.device) - 1)
        if self.cfg.retention_range is not None:
            lo, hi = self.cfg.retention_range
            self.retention[env_ids] = lo + (hi - lo) * torch.rand(n, device=self.device)

    # ----- replay support -----
    def restore(self, state: dict[str, torch.Tensor], env_ids: torch.Tensor | None = None):
        """Put envs (all by default) into a `snapshot` state: (n, ...) tensors, hub pose in the env frame."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n = len(env_ids)
        hub_pose = state["hub_pose"].clone()
        hub_pose[:, :3] += self.scene.env_origins[env_ids]
        robot_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        robot_pose[:, :3] += self.scene.env_origins[env_ids]
        for asset, pose, q in ((self.robot, robot_pose, state["robot_q"]), (self.hub, hub_pose, state["hub_q"])):
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
            asset.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)
        self.robot.set_joint_position_target_index(target=state["robot_q"], env_ids=env_ids)
        self.targets[env_ids] = state["targets"]
        self.was_out[env_ids] = state["was_out"].bool()
        self.hist_fresh[env_ids] = True
        self.success_steps[env_ids] = 0
        self.success[env_ids] = False
        self.succeeded[env_ids] = False

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Everything a reset needs to put env 0..N back in its present state (see `_reset_idx`)."""
        pose = torch.cat([self.hub.data.root_pos_w.torch - self.scene.env_origins, self.hub.data.root_quat_w.torch], 1)
        return dict(robot_q=self.robot.data.joint_pos.torch.clone(), hub_q=self.hub.data.joint_pos.torch.clone(),
                    hub_pose=pose, targets=self.targets.clone(), was_out=self.was_out.clone())


def _yaw_mul(yaw: torch.Tensor, quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Rotate xyzw quaternions about the world z axis by yaw (rad)."""
    from isaaclab.utils.math import quat_mul
    turn = torch.zeros(len(yaw), 4, device=yaw.device)
    turn[:, 2], turn[:, 3] = torch.sin(yaw / 2), torch.cos(yaw / 2)
    return quat_mul(turn, quat_xyzw)
