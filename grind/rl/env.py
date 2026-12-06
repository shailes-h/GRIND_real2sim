"""The task-agnostic half of a real2sim task's Isaac Lab environment: the bimanual YAM rig, its control, the
ground-truth replay (reset states, action prior), the start and randomisation curricula, success bookkeeping,
history, cameras.  A task subclasses `TaskEnv` and fills in its scene objects, its state, its success rule and its
reward levels (see `grind/tasks/README.md` for the contract and `grind.tasks.plug_usb.env` for an example).

Control is the real robot's: joint position targets for six joints per arm through a PD servo with the real gains
(gravity is compensated on the real arm and switched off on the simulated links), and a gripper opening in [0, 1]
driving both fingers.  The policy acts at 30 Hz like the recordings, moving each target by at most `action_scale`
(joints) or `GRIPPER_STEP` (openings) per step.

Success is the task's rule (`task_success_now`), held for `SUCCESS_HOLD` steps so a state passing through it does
not count.  The reward is 0.1 x the task's level (`task_level`: each phase pays more than the one before, success
most), plus `SUCCESS_BONUS` the first time, minus small action penalties and moving the workpiece far.

Ground truth (with a `demo_path`, states.npz of a successful replay): drills start at its states, where the start
curriculum (`grind.rl.curriculum.StartCurriculum`) finds the policy neither failing nor mastering, their arm
targets jolted; the rest start at the recorded start.  Every episode moves the workpiece on the table (up to
`workpiece_xy_noise`, `workpiece_yaw_noise`, times a scale that a `Ramp` can widen), and arms engaged with it in a
replay state move with it by IK (`grind.rl.retarget`).

Action prior (APEX, Sood et al. 2025): with a `prior_path`, the replay's targets pull the policy's toward the
replay's frame the episode is at, after the policy's own step: target += b PRIOR_PULL (ref - target), the
reference moved with the workpiece.  b decays from 1 to 0 over training (`prior_weight`), an imitation reward
scaled by b pays for following it, and drills go without it.  With b = 0 the policy acts alone, as on the robot.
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

from .curriculum import EDGE, Ramp, StartCurriculum
from .kinematics import Chain
from .retarget import Retargeter, engagement

FPS = 30.0                     # policy rate = the recordings' frame rate
SUCCESS_HOLD = 15              # policy steps (0.5 s) the success state must last
SUCCESS_BONUS = 10.0
IMITATION_SIGMA = 0.1          # rad, joint error scale of the imitation reward
PRIOR_PULL = 0.5               # share of the gap to the reference the prior closes per step, at full weight
GRIPPER_STEP = 0.15            # opening change per step at |action| = 1: the teleoperator's fastest (0.14 per frame)
WORKPIECE_DRIFT = 0.05         # m the workpiece may be pushed from its start before it costs reward
ARM_KP = (80.0, 80.0, 80.0, 10.0, 10.0, 10.0)      # N m/rad, the real controller (i2rt yam_v1.yml)
ARM_KD = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)
ARM_EFFORT = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)  # N m, motor command ranges
# The real gripper is a stiff position servo whose force is capped at 50 N: 0.0056 of the opening (0.5 mm)
# of squeeze already saturates it (`grind.sim.control.CLAMP_MARGIN`).  So: a stiff finger drive capped at 50 N.
FINGER_KP, FINGER_KD, FINGER_FORCE = 1.0e5, 100.0, 50.0   # N/m, N s/m, N
PAD_FRICTION = (1.0, 0.8)      # static, dynamic: knurled flexible-filament fingertips (`grind.sim.control`)
BROKEN_SPEED = 20.0            # m/s or rad/s: a copy moving faster than this has blown up and is restarted
FLANGE_T_TCP = ((0.0, -1.0, 0.0, 0.0), (1.0, 0.0, 0.0, 0.0), (0.0, 0.0, 1.0, 0.14465), (0.0, 0.0, 0.0, 1.0))
DEMO_FRACTION = 0.5            # of resets that are drills, with demo states and no other setting
ENGAGE_MARGIN = 0.03           # m beyond the workpiece's half diagonal: an arm's TCP this near moves with it ...
ENGAGE_BAND = 0.08             # m ... and from this much further out not at all (`grind.rl.retarget`)
REF_IK_ITERATIONS = 6          # per policy step, for the prior's reference on a moved workpiece
TRACK_RATE = 0.002             # weight of each finished episode in the logged success rates
HISTORY = 3                    # past steps each policy sees besides the present one (observations and actions)
IMAGE_NOISE = 0.02             # per-pixel noise of the student's images
IMAGE_GAIN = 0.15              # +- per colour channel, per episode
IMAGE_SHIFT = 0.08             # +- brightness, per episode
IMAGE_SCALE = 0.2              # rendered images are the real 640 x 480 ones scaled by this (128 x 96)

ACTIONS = 14                   # per arm six joint target steps, then the two gripper opening steps
ROBOT_OBSERVATIONS = 14 + 14 + 14 + 6      # joints + grippers, 0.1 x velocities, targets, both TCPs
CLOCK_OBSERVATIONS = 3                     # episode time, replay time, prior weight
PROPRIO = 14 + 14 + 14 + 1                 # the student's proprioception, one step


def observation_size(one_step: int, history: int) -> int:
    """The present observation, the last `history` ones and the last `history` actions."""
    return one_step * (history + 1) + ACTIONS * history


def yaw_quat_xyzw(yaw: float) -> tuple[float, float, float, float]:
    return (0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2))


def yaw_mul(yaw: torch.Tensor, quat_xyzw: torch.Tensor) -> torch.Tensor:
    """Rotate xyzw quaternions about the world z axis by yaw (rad)."""
    from isaaclab.utils.math import quat_mul
    turn = torch.zeros(len(yaw), 4, device=yaw.device)
    turn[:, 2], turn[:, 3] = torch.sin(yaw / 2), torch.cos(yaw / 2)
    return quat_mul(turn, quat_xyzw)


def load_scene(path: Path | str) -> dict:
    return json.loads(Path(path).read_text())


def pose_xyzw(T) -> tuple[tuple, tuple]:
    from scipy.spatial.transform import Rotation
    import numpy as np
    T = np.asarray(T, float)
    return tuple(T[:3, 3].tolist()), tuple(Rotation.from_matrix(T[:3, :3]).as_quat().tolist())     # scipy: xyzw


def robot_cfg(scene: dict, usd_dir: str) -> ArticulationCfg:
    """The bimanual YAM of scene["robot"] (urdf, start_state in the dataset layout, finger_stroke), fixed base at
    the env origin."""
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
            usd_dir=usd_dir,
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


def camera_cfgs(scene: dict, scale: float = IMAGE_SCALE) -> dict:
    """The rig's three cameras with their measured poses and intrinsics, rendered at `scale` of their size:
    top (fixed over the table) and one on each wrist (moves with the flange)."""
    from isaaclab.sensors import CameraCfg
    cams = {}
    for name, c in scene["cameras"].items():
        w, h = round(c["width"] * scale), round(c["height"] * scale)
        K = [c["fx"] * scale, 0.0, c["cx"] * scale, 0.0, c["fy"] * scale, c["cy"] * scale, 0.0, 0.0, 1.0]
        if name == "top":
            pos, rot = pose_xyzw(c["T_station_cam"])
            path = "{ENV_REGEX_NS}/top_rgb"
        else:
            pos, rot = (0.0, 0.0, 0.0), (0.0, 0.0, 0.0, 1.0)      # follows its link: `TaskEnv._move_wrist_cameras`
            path = "{ENV_REGEX_NS}/" + name + "_rgb"
        cams[name] = CameraCfg(prim_path=path, width=w, height=h, data_types=["rgb"], update_period=0.0,
                               spawn=sim_utils.PinholeCameraCfg.from_intrinsic_matrix(K, w, h, clipping_range=(0.03, 3.0)),
                               offset=CameraCfg.OffsetCfg(pos=pos, rot=rot, convention="ros"))
    return cams


@configclass
class TaskSceneCfg(InteractiveSceneCfg):
    light = AssetBaseCfg(prim_path="/World/light", spawn=sim_utils.DomeLightCfg(intensity=550.0, color=(1.0, 0.97, 0.92)))


@configclass
class TaskEnvCfg(DirectRLEnvCfg):
    scene_path: str = ""
    decimation = 8
    episode_length_s = 20.0
    action_space = ACTIONS
    observation_space = 1           # set by the task's `make_cfg` (`observation_size`)
    state_space = 0
    action_scale = 0.03             # rad per step at |action| = 1 (0.9 rad/s at 30 Hz; the teleop's p99 is 0.4-1.1)
    demo_path: str | None = None    # states.npz of a successful ground-truth replay: drill states
    workpiece_xy_noise: float = 0.05            # m, half-range of the workpiece's start position (full scale)
    workpiece_yaw_noise: float = math.radians(30.0)
    dr_scale: float = 1.0           # share of the workpiece ranges used; with `dr_ramp` the start of a widening `Ramp`
    dr_ramp: bool = False
    finger_kp: float = FINGER_KP
    finger_force: float = FINGER_FORCE
    terminate_on_success: bool = False
    success_value: float = 0.0      # paid when an episode ends at success: what holding it would have earned
    history: int = HISTORY
    prior_path: str | None = None   # states.npz of a successful ground-truth replay: its `targets` are the action prior
    prior_hold: int = 0             # env steps at full prior weight ...
    prior_decay: int = 1            # ... then env steps of cosine decay to 0
    imitation_weight: float = 0.3   # reward per step for following the prior exactly, times its weight
    end_tail: int | None = None     # with demo states: end episodes this many steps after the replay's last frame
    # Drills (with demo states): episodes that start at a replay state, the arms' targets jolted, without the
    # prior.  Where on the replay: the start curriculum's frontier, or a fixed `drill_window_s` (evaluation).
    drill_fraction: float = 0.0     # of all resets
    drill_window_s: tuple[float, float] | None = None   # replay clock (s); None: the start curriculum
    drill_episode_s: float = 8.0    # with a window: drills end this long after it
    drill_noise: float = 0.01       # rad, std of the arm targets' jolt per joint (~5 mm at the tool)
    drill_prior: bool = False       # drills follow the prior too (the difficulty scan: the replay alone)
    sim: SimulationCfg = SimulationCfg(
        dt=1 / 240,
        gravity=(0.0, 0.0, -9.81),
        physics=PhysxCfg(solver_type=1, max_position_iteration_count=32, max_velocity_iteration_count=1,
                         bounce_threshold_velocity=0.2, gpu_max_rigid_contact_count=2**23, gpu_max_rigid_patch_count=2**22,
                         gpu_collision_stack_size=2**27),
    )
    scene: TaskSceneCfg = TaskSceneCfg(num_envs=16, env_spacing=1.5, replicate_physics=True)


def base_cfg(cfg: TaskEnvCfg, scene: dict, scene_path: str, num_envs: int, usd_dir: str, cameras: bool = False,
             image_scale: float = IMAGE_SCALE, **overrides) -> TaskEnvCfg:
    """Fill the rig's part of a task's cfg: robot, table, cameras, and `overrides` of cfg fields."""
    cfg.scene_path = scene_path
    cfg.scene.num_envs = num_envs
    cfg.scene.robot = robot_cfg(scene, usd_dir)
    for k in ("finger_kp", "finger_force"):
        if k in overrides:
            setattr(cfg, k, overrides.pop(k))
    cfg.scene.robot.actuators["fingers"].stiffness = cfg.finger_kp
    cfg.scene.robot.actuators["fingers"].effort_limit_sim = cfg.finger_force
    if "physics_dt" in overrides:             # keep the 30 Hz policy rate
        cfg.sim.dt = overrides.pop("physics_dt")
        cfg.decimation = round(1 / FPS / cfg.sim.dt)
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
    return cfg


def replay_episodes(cfg: TaskEnvCfg, demo_path: str, demo_fraction: float = DEMO_FRACTION) -> TaskEnvCfg:
    """Episodes on the ground-truth replay's clock: some are drills from its states (`demo_fraction`), all end
    5 s after its last frame.  The policy observes that clock."""
    import numpy as np
    cfg.demo_path, cfg.drill_fraction = demo_path, demo_fraction
    cfg.end_tail = int(5 * FPS)
    frames = len(np.load(demo_path)["targets"])
    cfg.episode_length_s = max(cfg.episode_length_s, frames / FPS + 10.0)
    return cfg


class TaskEnv(DirectRLEnv):
    """A task on the bimanual YAM rig.  Subclasses set the class attributes and implement the `task_*` methods."""

    cfg: TaskEnvCfg
    TASK_ASSETS: tuple[str, ...] = ()       # scene keys of the task's articulations; their pose and joints are reset state
    WORKPIECE: str = ""                     # the one of them randomised on the table (engaged arms follow it)
    WORKPIECE_BODY: str = ""                # its body whose pose is "the workpiece's pose"
    TASK_FLAGS: tuple[str, ...] = ()        # per-env bool attributes that are task progress (snapshot / reset state)
    TASK_OBSERVATIONS: int = 0              # width of `task_observation`

    def __init__(self, cfg: TaskEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        import numpy as np

        self.scene_info = load_scene(cfg.scene_path)
        self.robot: Articulation = self.scene["robot"]
        self.assets = {name: self.scene[name] for name in self.TASK_ASSETS}
        self.workpiece = self.assets[self.WORKPIECE]
        self.workpiece_body = self.workpiece.body_names.index(self.WORKPIECE_BODY)
        names = self.robot.joint_names
        self.arm_ids = [names.index(f"{a}_joint{i + 1}") for a in ("left", "right") for i in range(6)]
        self.finger_ids = [[names.index(f"{a}_joint7"), names.index(f"{a}_joint8")] for a in ("left", "right")]
        self.flange_ids = [self.robot.body_names.index(f"{a}_gripper") for a in ("left", "right")]
        self.stroke = self.scene_info["robot"]["finger_stroke"]
        self.flange_T_tcp = torch.tensor(FLANGE_T_TCP, dtype=torch.float32, device=self.device)
        n, dev = self.num_envs, self.device
        self.targets = torch.zeros(n, 14, device=dev)                  # arm q (12) + grippers (2)
        for flag in self.TASK_FLAGS:
            setattr(self, flag, torch.zeros(n, dtype=torch.bool, device=dev))
        self.success = torch.zeros(n, dtype=torch.bool, device=dev)
        self.succeeded = torch.zeros(n, dtype=torch.bool, device=dev)        # this episode
        self.success_steps = torch.zeros(n, dtype=torch.long, device=dev)
        self.image_jitter = torch.tensor([1.0, 1.0, 1.0, 0.0], device=dev).repeat(n, 1)
        self.start_state = torch.tensor(self.scene_info["robot"]["start_state"], dtype=torch.float32, device=dev)
        self.previous_actions = torch.zeros(n, 14, device=dev)
        self.workpiece_start = torch.zeros(n, 2, device=dev)               # x, y (env frame)
        self.broken = torch.zeros(n, dtype=torch.bool, device=dev)
        self._set_pad_friction()
        self.wrist_cameras = {}
        for arm in ("left", "right"):
            if f"{arm}_wrist_camera" in self.scene.keys():
                pos, rot = pose_xyzw(self.scene_info["cameras"][f"{arm}_wrist"]["T_link_cam"])
                self.wrist_cameras[arm] = (self.robot.body_names.index(f"{arm}_camera"), torch.tensor(pos, device=dev),
                                           torch.tensor(rot, device=dev))
        self.demo = None
        if cfg.demo_path:
            d = np.load(cfg.demo_path)
            self.demo = {k: torch.tensor(d[k], dtype=torch.float32, device=dev) for k in d.files}
            for flag in self.TASK_FLAGS:
                self.demo[flag] = self.demo[flag].bool()
        self.prior = None                        # (K, 14) reference targets, frame k = k / 30 s into the replay
        self.ref_k = torch.zeros(n, dtype=torch.long, device=dev)
        self.prior_step0 = 0                     # env steps already trained (a resumed run continues the schedule)
        self.beta = 0.0
        self.ref = None                          # this step's reference (N, 14), when the prior acts
        if cfg.prior_path:
            self.prior = torch.tensor(np.load(cfg.prior_path)["targets"], dtype=torch.float32, device=dev)
            if self.demo is not None:
                assert len(self.prior) == len(self.demo["targets"]), "prior and demo states must be the same replay"
        # the replay's frame each env is at (`ref_k`): the prior's index, and with demo states an episode ends
        # `cfg.end_tail` steps after the replay's last frame, wherever it started
        self.start_k = torch.full((n,), -1, dtype=torch.long, device=dev)
        self.ref_len = len(self.prior) if self.prior is not None else len(self.demo["targets"]) if self.demo is not None else 0
        self.drill = torch.zeros(n, dtype=torch.bool, device=dev)
        self.end_k = torch.full((n,), 2 ** 62, dtype=torch.long, device=dev)
        # history: the last `cfg.history` observations and actions, newest first; filled with the first
        # observation (and zero actions) of each episode
        h, one = self.cfg.history, self.one_step_observations()
        self.hist_obs = torch.zeros(n, h, one, device=dev)
        self.hist_prop = torch.zeros(n, h, PROPRIO, device=dev)
        self.hist_act = torch.zeros(n, h, ACTIONS, device=dev)
        self.hist_fresh = torch.ones(n, dtype=torch.bool, device=dev)
        self.last_obs = torch.zeros(n, one, device=dev)
        self.last_prop = torch.zeros(n, PROPRIO, device=dev)
        # the workpiece's randomised move at each episode's start (dx, dy, dyaw about pivot x, y; env frame), and
        # the arms' engagement with it at each replay frame
        self.dr = torch.zeros(n, 5, device=dev)
        self.dr_level = torch.zeros(n, dtype=torch.long, device=dev)
        self.dr_edge = torch.zeros(n, dtype=torch.bool, device=dev)
        chains = [Chain(self.scene_info["robot"]["urdf"], f"{a}_gripper", dev, tip_T_tool=FLANGE_T_TCP)
                  for a in ("left", "right")]
        assert [j for c in chains for j in c.joint_names] == [names[i] for i in self.arm_ids], "IK chains vs arm joints"
        self.retarget = Retargeter(chains)
        self.engage = None
        replay = cfg.demo_path or cfg.prior_path
        if replay:
            d = np.load(replay)
            q = torch.tensor(d["robot_q"], dtype=torch.float32, device=dev)[:, self.arm_ids].reshape(-1, 2, 6)
            near = self.workpiece_radius() + ENGAGE_MARGIN
            xy = torch.tensor(d[f"{self.WORKPIECE}_pose"][:, :2], dtype=torch.float32, device=dev)
            self.engage = engagement(self.retarget.tcp(q)[..., :2], xy, near, near + ENGAGE_BAND)   # (K, 2)
        self.ramp = Ramp(cfg.dr_scale) if cfg.dr_ramp else None
        self.starts = StartCurriculum(self.ref_len, fps=FPS, device=dev) if self.ref_len else None
        self.drill_success, self.task_success = float("nan"), float("nan")     # running rates (logged)

    # ----- the task's part -----
    def workpiece_radius(self) -> float:
        """m, the workpiece's half extent on the table (arms within it plus `ENGAGE_MARGIN` move with it)."""
        raise NotImplementedError

    def task_state(self) -> dict[str, torch.Tensor]:
        """Everything the task's rule, levels and observation need, per env."""
        raise NotImplementedError

    def task_update(self, s: dict):
        """Once per policy step, before success and reward: update the progress flags (`TASK_FLAGS`)."""

    def task_success_now(self, s: dict) -> torch.Tensor:
        """(N,) the success rule at this instant (held for `SUCCESS_HOLD` steps it is success)."""
        raise NotImplementedError

    def task_level(self, s: dict) -> torch.Tensor:
        """(N,) reward level: each phase above every earlier one, success (`self.success`) the highest."""
        raise NotImplementedError

    def task_observation(self, s: dict) -> torch.Tensor:
        """(N, TASK_OBSERVATIONS) privileged task features for the teacher, env frame."""
        raise NotImplementedError

    def task_log(self, s: dict) -> dict[str, torch.Tensor]:
        """Scalars to log each step (share of envs at each step of the task's funnel)."""
        return {}

    def task_failed(self) -> torch.Tensor:
        """(N,) the episode cannot go on (e.g. the workpiece fell off the table).  Called before `task_state`
        is fresh for the step (Isaac Lab asks for dones before rewards): read the simulator directly."""
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def task_apply(self):
        """Before every physics step: task forces (e.g. a port's retention)."""

    def task_reset(self, env_ids: torch.Tensor):
        """Per-episode randomisation of the task's physics (e.g. retention force)."""

    def task_milestones(self) -> dict[str, torch.Tensor]:
        """(N,) bools per milestone of the task reached so far this episode (evaluation reports when)."""
        return {}

    def task_labels(self) -> list[str]:
        """A few words per env on where it is in the task (video captions)."""
        return [""] * self.num_envs

    def replay_helper(self, k: int, targets: torch.Tensor) -> torch.Tensor:
        """`grind.rl.replay`: the targets (N, 14, dataset layout) for recorded frame k; a task may take over a part
        the teleoperator did by eye (e.g. finding a port). Default: the recording."""
        return targets

    def task_progress(self) -> torch.Tensor:
        """(N,) reward level of the present state, without the step's penalties (`grind.rl.audit`)."""
        return self.task_level(self.task_state())

    # ----- the rig -----
    def one_step_observations(self) -> int:
        return ROBOT_OBSERVATIONS + self.TASK_OBSERVATIONS + CLOCK_OBSERVATIONS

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

    def tcp(self) -> torch.Tensor:
        """(N, 2, 3) both tool centre points (between the fingertips), env frame."""
        from isaaclab.utils.math import quat_apply
        p = self.robot.data.body_pos_w.torch[:, self.flange_ids]
        q = self.robot.data.body_quat_w.torch[:, self.flange_ids]
        offset = self.flange_T_tcp[:3, 3].expand(p.shape[0], 2, 3)
        return p + quat_apply(q.reshape(-1, 4), offset.reshape(-1, 3)).reshape(-1, 2, 3) - self.scene.env_origins[:, None]

    def gripper_opening(self) -> torch.Tensor:
        q = self.robot.data.joint_pos.torch
        return torch.stack([q[:, self.finger_ids[a][0]] for a in range(2)], 1) / self.stroke

    def workpiece_pose(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Position (N, 3, env frame) and xyzw quaternion (N, 4) of the workpiece body."""
        p = self.workpiece.data.body_pos_w.torch[:, self.workpiece_body] - self.scene.env_origins
        return p, self.workpiece.data.body_quat_w.torch[:, self.workpiece_body]

    # ----- action prior -----
    def prior_weight(self) -> float:
        t = self.common_step_counter + self.prior_step0
        if t < self.cfg.prior_hold:
            return 1.0
        x = (t - self.cfg.prior_hold) / max(self.cfg.prior_decay, 1)
        return 0.5 * (1.0 + math.cos(math.pi * x)) if x < 1.0 else 0.0

    def reference(self) -> torch.Tensor:
        """(N, 14) the prior's targets at each env's reference frame, the arms moved with the episode's workpiece
        move as far as they are engaged with it at that frame (IK, `grind.rl.retarget`)."""
        k = self.ref_k.clamp(max=len(self.prior) - 1)
        ref = self.prior[k].clone()
        moved = (self.dr[:, :3].abs().sum(1) > 0).nonzero()[:, 0]
        if len(moved) and self.engage is not None:
            q, _ = self.retarget.move(ref[moved, :12].reshape(-1, 2, 6), self.dr[moved, :3], self.dr[moved, 3:5],
                                      self.engage[k[moved]], iterations=REF_IK_ITERATIONS)
            ref[moved, :12] = q.reshape(-1, 12)
        return ref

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
                guided = self.guided().float()[:, None]
                self.targets += self.beta * PRIOR_PULL * guided * (self.ref - self.targets)
                self.targets[:, :12] = torch.maximum(torch.minimum(self.targets[:, :12], limits[..., 1]), limits[..., 0])

    def guided(self) -> torch.Tensor:
        """(N,) envs the prior acts on: not drills (unless `drill_prior`)."""
        return torch.ones_like(self.drill) if self.cfg.drill_prior else ~self.drill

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
        self.task_apply()

    # ----- RL interface -----
    def _get_observations(self) -> dict:
        """Teacher observation (privileged): robot, task, clock; all in the env frame.  Student: what the real
        robot has (joints, its targets, the clock, cameras)."""
        s = self.task_state()
        q = self.robot.data.joint_pos.torch
        dq = self.robot.data.joint_vel.torch
        arm_q = torch.cat([q[:, self.arm_ids], self.gripper_opening()], 1)
        arm_dq = torch.cat([dq[:, self.arm_ids], dq[:, [self.finger_ids[0][0], self.finger_ids[1][0]]] / self.stroke], 1)
        obs = torch.cat([arm_q, 0.1 * arm_dq, self.targets, self.tcp().reshape(-1, 6), self.task_observation(s),
                         torch.stack([self.episode_length_buf.float() / self.max_episode_length,
                                      self.ref_k.float() / max(self.ref_len, 1),
                                      self.beta * self.guided().float()], 1)], 1)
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
        return self.ref_len / FPS if self.ref_len else self.cfg.episode_length_s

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
        self.task_update(s)
        now = self.task_success_now(s)
        self.success_steps = torch.where(now, self.success_steps + 1, torch.zeros_like(self.success_steps))
        self.success = self.success_steps >= SUCCESS_HOLD
        level = self.task_level(s)
        first = self.success & ~self.succeeded
        self.succeeded |= self.success
        log = dict(success=self.success.float().mean(), succeeded=self.succeeded.float().mean())
        log.update(self.task_log(s))
        log.update(drill_success=torch.tensor(self.drill_success, device=self.device),   # finished episodes: drills,
                   task_success=torch.tensor(self.task_success, device=self.device),     # the task from its start
                   dr_scale=torch.tensor(self.ramp.scale if self.ramp else self.cfg.dr_scale, device=self.device),
                   broken=self.broken.float().mean())
        if self.starts is not None:
            for key, v in self.starts.summary().items():
                log[f"drill_{key}"] = torch.tensor(float(v), device=self.device)
        self.extras["log"] = log
        drift = torch.linalg.norm(self.workpiece_pose()[0][:, :2] - self.workpiece_start, dim=1)
        rate = ((self.actions - self.previous_actions) ** 2).sum(1)
        self.previous_actions = self.actions.clone()
        reward = 0.1 * level + SUCCESS_BONUS * first.float() - 2.0 * torch.clamp(drift - WORKPIECE_DRIFT, min=0.0) \
            - 0.005 * rate - 0.002 * (self.actions[:, :12] ** 2).sum(1)
        if self.cfg.terminate_on_success:      # the episode ends here: pay what staying successful would have
            reward = reward + self.cfg.success_value * first.float()
        if self.prior is not None:
            self.extras["log"]["prior_weight"] = torch.tensor(self.beta, device=self.device)
        if self.ref is not None:
            err = ((self.robot.data.joint_pos.torch[:, self.arm_ids] - self.ref[:, :12]) ** 2).mean(1)
            reward = reward + self.cfg.imitation_weight * self.beta * torch.exp(-err / IMITATION_SIGMA ** 2) * self.guided()
        return torch.where(self.broken, torch.zeros_like(reward), torch.nan_to_num(reward))

    def _get_dones(self) -> tuple[torch.Tensor, torch.Tensor]:
        self.broken = self.is_broken()
        failed = self.task_failed()
        timeout = self.episode_length_buf >= self.max_episode_length - 1
        timeout |= self.ref_k >= self.end_k
        return (self.success & self.cfg.terminate_on_success) | failed | self.broken, timeout

    def is_broken(self) -> torch.Tensor:
        """(N,) copies whose simulation has blown up (non-finite or absurdly fast): rare, from violent contacts
        under random exploration; they are restarted and earn nothing for that step."""
        robot_v = self.robot.data.joint_vel.torch[:, self.arm_ids]
        parts, fast = [self.robot.data.joint_pos.torch, robot_v], robot_v.abs().amax(1) > BROKEN_SPEED
        for asset in self.assets.values():
            v = asset.data.body_lin_vel_w.torch
            parts += [asset.data.body_pos_w.torch.flatten(1), v.flatten(1)]
            fast |= torch.nan_to_num(v, nan=1e9).norm(dim=-1).amax(1) > BROKEN_SPEED
        return ~torch.isfinite(torch.cat(parts, 1)).all(1) | fast

    def _judge(self, env_ids: torch.Tensor):
        """Finished episodes feed the curricula and the logged success rates."""
        ids = env_ids[self.start_k[env_ids] >= 0]                 # not the very first reset
        if len(ids) == 0:
            return
        won, drill = self.succeeded[ids], self.drill[ids]

        def track(rate: float, x: torch.Tensor) -> float:
            if len(x) == 0:
                return rate
            keep = (1 - TRACK_RATE) ** len(x)
            mean = float(x.float().mean())
            return mean if math.isnan(rate) else keep * rate + (1 - keep) * mean

        self.drill_success = track(self.drill_success, won[drill])
        self.task_success = track(self.task_success, won[~drill])
        if self.starts is not None and self.cfg.drill_window_s is None and drill.any():
            self.starts.record(self.start_k[ids][drill], won[drill])
        if self.ramp is not None:
            self.ramp.record(self.dr_level[ids], self.dr_edge[ids], won)

    def _reset_idx(self, env_ids):
        super()._reset_idx(env_ids)
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        n, dev = len(env_ids), self.device
        self._judge(env_ids)
        # the recorded start ...
        robot_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        robot_pose[:, :3] += self.scene.env_origins[env_ids]
        robot_q = self.robot.data.default_joint_pos.torch[env_ids].clone()
        poses = {k: a.data.default_root_pose.torch[env_ids].clone() for k, a in self.assets.items()}
        joints = {k: a.data.default_joint_pos.torch[env_ids].clone() for k, a in self.assets.items()}
        start = self.start_state.expand(n, -1)
        targets = torch.zeros(n, 14, device=dev)
        targets[:, :6], targets[:, 6:12], targets[:, 12], targets[:, 13] = start[:, 0:6], start[:, 7:13], start[:, 6], start[:, 13]
        flags = {f: torch.zeros(n, dtype=torch.bool, device=dev) for f in self.TASK_FLAGS}
        ref_k = torch.zeros(n, dtype=torch.long, device=dev)
        end_k = torch.full((n,), 2 ** 62, dtype=torch.long, device=dev)
        if self.ref_len and self.cfg.end_tail is not None:
            end_k[:] = self.ref_len - 1 + self.cfg.end_tail
        # ... or a drill: a state of the ground-truth replay
        drill = torch.zeros(n, dtype=torch.bool, device=dev)
        if self.demo is not None and self.cfg.drill_fraction > 0:
            drill = torch.rand(n, device=dev) < self.cfg.drill_fraction
            m = int(drill.sum())
            if self.cfg.drill_window_s is None:
                k = self.starts.sample(m)
            else:
                a, b = (int(t * FPS) for t in self.cfg.drill_window_s)
                k = torch.randint(a, b, (m,), device=dev)
                end_k[drill] = b + int(self.cfg.drill_episode_s * FPS)
            ref_k[drill] = k
            robot_q[drill] = self.demo["robot_q"][k]
            targets[drill] = self.demo["targets"][k]
            for name in self.assets:
                poses[name][drill] = self.demo[f"{name}_pose"][k]
                joints[name][drill] = self.demo[f"{name}_q"][k]
            for f in self.TASK_FLAGS:
                flags[f][drill] = self.demo[f][k]
        # the workpiece moved on the table (about its own centre), everything on or in it and engaged arms with it
        scale = self.ramp.scale if self.ramp is not None else self.cfg.dr_scale
        u = torch.rand(n, 3, device=dev) * 2 - 1
        span = torch.tensor([self.cfg.workpiece_xy_noise, self.cfg.workpiece_xy_noise, self.cfg.workpiece_yaw_noise], device=dev)
        shift = u * span * scale
        edge = u.abs().amax(1) >= EDGE
        pivot = poses[self.WORKPIECE][:, :2].clone()
        if self.engage is not None and (shift.abs().sum(1) > 0).any():
            w = torch.where(drill[:, None], self.engage[ref_k], torch.zeros(n, 2, device=dev))
            arms, ok = self.retarget.move(robot_q[:, self.arm_ids].reshape(n, 2, 6), shift, pivot, w)
            aims, ok_t = self.retarget.move(targets[:, :12].reshape(n, 2, 6), shift, pivot, w)
            ok &= ok_t
            shift[~ok], edge[~ok] = 0.0, False                    # out of reach: this one keeps the replay's pose
            robot_q[:, self.arm_ids] = torch.where(ok[:, None], arms.reshape(n, 12), robot_q[:, self.arm_ids])
            targets[:, :12] = torch.where(ok[:, None], aims.reshape(n, 12), targets[:, :12])
        for pose in poses.values():            # every task asset turns about the workpiece's centre
            c, s_ = torch.cos(shift[:, 2]), torch.sin(shift[:, 2])
            r = pose[:, :2] - pivot
            pose[:, 0] = pivot[:, 0] + c * r[:, 0] - s_ * r[:, 1] + shift[:, 0]
            pose[:, 1] = pivot[:, 1] + s_ * r[:, 0] + c * r[:, 1] + shift[:, 1]
            pose[:, 3:7] = yaw_mul(shift[:, 2], pose[:, 3:7])
        targets[drill, :12] += self.cfg.drill_noise * torch.randn(int(drill.sum()), 12, device=dev)
        self.start_k[env_ids] = ref_k
        self._write_state(env_ids, robot_pose, robot_q, poses, joints)
        self.workpiece_start[env_ids] = poses[self.WORKPIECE][:, :2]          # env frame (`_write_state` adds the origins to a copy)
        self.targets[env_ids] = targets
        for f in self.TASK_FLAGS:
            getattr(self, f)[env_ids] = flags[f]
        self.dr[env_ids] = torch.cat([shift, pivot], 1)
        self.dr_level[env_ids] = self.ramp.level if self.ramp is not None else 0
        self.dr_edge[env_ids] = edge
        self.ref_k[env_ids] = ref_k
        self.end_k[env_ids] = end_k
        self.drill[env_ids] = drill
        self._fresh(env_ids)
        self.previous_actions[env_ids] = 0.0
        self.image_jitter[env_ids, :3] = 1.0 + IMAGE_GAIN * (2 * torch.rand(n, 3, device=dev) - 1)
        self.image_jitter[env_ids, 3] = IMAGE_SHIFT * (2 * torch.rand(n, device=dev) - 1)
        self.task_reset(env_ids)

    def _write_state(self, env_ids, robot_pose, robot_q, poses, joints):
        """Root poses (env frame for the task's assets), joints, zero velocities."""
        n = len(env_ids)
        items = [(self.robot, robot_pose, robot_q)]
        for name, asset in self.assets.items():
            pose = poses[name].clone()
            pose[:, :3] += self.scene.env_origins[env_ids]
            items.append((asset, pose, joints[name]))
        for asset, pose, q in items:
            asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
            asset.write_root_velocity_to_sim_index(root_velocity=torch.zeros(n, 6, device=self.device), env_ids=env_ids)
            asset.write_joint_position_to_sim_index(position=q, env_ids=env_ids)
            asset.write_joint_velocity_to_sim_index(velocity=torch.zeros_like(q), env_ids=env_ids)

    def _fresh(self, env_ids):
        self.hist_fresh[env_ids] = True
        self.success_steps[env_ids] = 0
        self.success[env_ids] = False
        self.succeeded[env_ids] = False

    def curriculum_state(self) -> dict:
        """What a resumed run needs to continue its curricula (saved beside each checkpoint by `train`)."""
        return dict(starts=self.starts.state_dict() if self.starts is not None else None,
                    ramp=self.ramp.state_dict() if self.ramp is not None else None)

    def load_curriculum_state(self, d: dict):
        if d.get("starts") and self.starts is not None:
            self.starts.load_state_dict(d["starts"])
        if d.get("ramp") and self.ramp is not None:
            self.ramp.load_state_dict(d["ramp"])

    # ----- replay support -----
    def restore(self, state: dict[str, torch.Tensor], env_ids: torch.Tensor | None = None):
        """Put envs (all by default) into a `snapshot` state: (n, ...) tensors, asset poses in the env frame."""
        if env_ids is None:
            env_ids = torch.arange(self.num_envs, device=self.device)
        robot_pose = self.robot.data.default_root_pose.torch[env_ids].clone()
        robot_pose[:, :3] += self.scene.env_origins[env_ids]
        self._write_state(env_ids, robot_pose, state["robot_q"], {k: state[f"{k}_pose"] for k in self.assets},
                          {k: state[f"{k}_q"] for k in self.assets})
        self.robot.set_joint_position_target_index(target=state["robot_q"], env_ids=env_ids)
        self.targets[env_ids] = state["targets"]
        for f in self.TASK_FLAGS:
            getattr(self, f)[env_ids] = state[f].bool()
        self._fresh(env_ids)

    def snapshot(self) -> dict[str, torch.Tensor]:
        """Everything a reset needs to put env 0..N back in its present state (see `_reset_idx`)."""
        out = dict(robot_q=self.robot.data.joint_pos.torch.clone(), targets=self.targets.clone())
        for name, a in self.assets.items():
            out[f"{name}_pose"] = torch.cat([a.data.root_pos_w.torch - self.scene.env_origins, a.data.root_quat_w.torch], 1)
            out[f"{name}_q"] = a.data.joint_pos.torch.clone()
        for f in self.TASK_FLAGS:
            out[f] = getattr(self, f).clone()
        return out
