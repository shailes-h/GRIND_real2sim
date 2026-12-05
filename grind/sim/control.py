"""What the simulated robot is asked to do: drive constants and the recorded episode as joint targets.

Pure numpy/scipy (no simulator), so the time base and the command mapping can be tested on their own.

Arm joints follow the recorded `state` (where the real arm was), not the recorded `action` (where it was told
to go).  The real controller is a soft PD loop (kp 80 / 10 N m/rad) with gravity and friction feed-forward, and
the real arm lags its command by about three control steps and settles 0.3-2 deg away from it; reproducing that
from the action needs the real friction, motor dynamics and controller timing, none of which are recorded
(tried: the action through the vendor gains ends 14-17 mm rms from the recorded tool position).  The state
already contains all of it.  Two servos can follow it (`SERVOS`):

  impedance   the real controller's gains about the recorded state, plus the torque that the recorded motion
              itself needs (inverse dynamics of the simulated arm, applied as feed-forward).  In free space the
              feed-forward alone produces the motion; where the scene is a few millimetres off, the arm yields
              and pushes with the real stiffness (80 N m/rad at the shoulder is about 0.3 N per mm at the tool).
  stiff       a stiff position servo whose torque is capped, joint by joint and frame by frame, at what the
              real controller applied.  Kept for comparison: inside the cap it presses as hard as it can.

Gravity is switched off on the robot links in both (the real controller compensates it).

The gripper is different, because it must squeeze objects with the real force.  While the fingers move freely
their target is the measured opening.  While they are blocked by an object (the command is tighter than the
state and the fingers do not close), the real controller limits the motor torque to a set clamping force; the
simulated target is then put far enough inside the object that the drive pushes with its force limit, which
is that clamping force.

Time: one recorded frame per control step, but the policy pauses for about a second after every chunk of
actions.  The replay runs in real time (`capture_timestamp`).  Within a chunk the motion between two frames is
interpolated; over a pause the arm is taken to reach the next recorded pose within `SETTLE_S` and then wait
(it is settling on the last command of the chunk; the states on both sides of a pause confirm it).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import binary_opening, binary_propagation

from ..robots.yam import ARMS, YamStation
from .dynamics import inverse_dynamics

PHYSICS_DT = 1.0 / 480       # s
PAUSE_S = 0.5                # a recorded step longer than this is a pause between action chunks
SETTLE_S = 0.3               # the arm has reached its resting pose this long after a pause began
LEAD_IN_S = 0.5              # the first recorded pose is held this long before the replay starts (scene settles)

SERVOS = ("impedance", "stiff")

# Stiff servo.  Stiffness and damping are simulation choices: above them the tracking error no longer falls,
# because the torque limits take over.  Effort and speed limits (both servos) are the command ranges of the motors
# in the vendor driver (third_party/i2rt/i2rt/motor_drivers/utils.py: DM4340 on joints 1-3, DM4310 on joints 4-6).
ARM_STIFFNESS = 1.0e5                                       # N m / rad
ARM_DAMPING = 1.0e3                                         # N m s / rad
ARM_MAX_EFFORT = (28.0, 28.0, 28.0, 10.0, 10.0, 10.0)       # N m
ARM_MAX_SPEED = (10.0, 10.0, 10.0, 30.0, 30.0, 30.0)        # rad / s

# The real joint controller (third_party/i2rt/i2rt/robots/config/yam_v1.yml): torque = kp (command - position)
# - kd velocity, on top of gravity and friction compensation.  The recording holds command and position, so the
# torque the real arm had available at each moment is known, and the stiff servo is not allowed more than that
# plus a margin.  The margin covers what the recording does not show (the friction feed-forward of 0.3 / 0.06
# N m, gravity compensation error, torque between two frames).
REAL_KP = (80.0, 80.0, 80.0, 10.0, 10.0, 10.0)              # N m / rad
REAL_KD = (5.0, 5.0, 5.0, 1.5, 1.5, 1.5)                    # N m s / rad
EFFORT_MARGIN = (2.8, 2.8, 2.8, 1.0, 1.0, 1.0)              # N m, a tenth of the motor range
EFFORT_WINDOW = 3                                           # frames on either side whose torque counts (0.1 s)

# Gripper servo, from third_party/i2rt/i2rt/robots/config/linear_4310.yml and get_robot.py, converted from the
# motor (rad, N m) to the driven finger joint (m, N).  The other finger mirrors it through the mimic joint, so
# a force f on the driven joint clamps an object with f / 2 between the fingers.
MOTOR_STROKE = 6.57           # rad, motor travel over the full opening
OPENING_STROKE = 0.096        # m, distance the two fingers travel apart
MOTOR_KP, MOTOR_KD = 20.0, 0.5            # N m / rad, N m s / rad
CLAMP_FORCE = 50.0            # N between the fingers: `limit_gripper_force` of the vendor's YAM factory
_RAD_PER_FINGER_M = 2 * MOTOR_STROKE / OPENING_STROKE
# A tenth of the real servo stiffness (3.7e5 N/m): PhysX's drive delivers its force limit accurately only up to
# about this stiffness at PHYSICS_DT (measured on a clamped block: 50 N per finger here, 34.5 N at the full
# stiffness).  Free fingers still follow their target to a few micrometres.
FINGER_STIFFNESS = 0.1 * MOTOR_KP * _RAD_PER_FINGER_M ** 2  # N / m     (3.7e4)
FINGER_DAMPING = MOTOR_KD * _RAD_PER_FINGER_M ** 2          # N s / m   (9.4e3)
FINGER_MAX_FORCE = 2 * CLAMP_FORCE                          # N on the driven joint
FINGER_MAX_SPEED = 30.0 / _RAD_PER_FINGER_M                 # m / s, DM4310 speed range
# How far inside a held object the finger target is put.  Measured on clamped blocks 6-60 mm wide: 10 mm gives
# 50.0 N per finger, steady (50.0-50.1 N on 12, 30 and 50 mm blocks with the hull fingers); 5 mm chatters
# (44 +- 6 N), 20-30 mm overshoots the limit by 5-9 %.
SQUEEZE_DEPTH = 0.010                                       # m

# Fingertips are printed from a flexible filament with a knurled face.  Rubber-like fingers on cardboard, plastic
# or metal: friction coefficients around 1 (assumed; not measured on this gripper).
PAD_STATIC_FRICTION = 1.0
PAD_DYNAMIC_FRICTION = 0.8

# A gripper starts to hold something when its command is at least BLOCK_MARGIN (of the full opening) tighter than
# its state while the fingers close slower than CLOSING_SPEED (per frame), for BLOCK_FRAMES frames or more.  In
# free motion the state follows the command within 0.015 once the fingers stop, and closes faster while they
# move.  Once holding, it keeps squeezing with the full clamping force for as long as the fingers stay stalled
# with the command more than CLAMP_MARGIN tighter than the state: that error already saturates the real force
# limit (kp 20 N m/rad over 6.57 rad of stroke against 0.73 N m for 50 N).
BLOCK_MARGIN = 0.03
CLOSING_SPEED = 0.01
BLOCK_FRAMES = 5
CLAMP_MARGIN = CLAMP_FORCE * OPENING_STROKE / (MOTOR_KP * MOTOR_STROKE ** 2)      # 0.0056 of the opening


def blocked(state: np.ndarray, action: np.ndarray) -> np.ndarray:
    """(T,) gripper openings and commands in [0, 1] -> (T,) bool, the frames in which the gripper squeezes something."""
    stalled = -np.gradient(state) < CLOSING_SPEED
    onset = binary_opening((state - action > BLOCK_MARGIN) & stalled, np.ones(BLOCK_FRAMES, bool))
    return binary_propagation(onset, mask=(state - action > CLAMP_MARGIN) & stalled)


def joint_targets(station: YamStation, state: np.ndarray, action: np.ndarray) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """(T, 14) recorded states and actions -> driven joint name -> (T,) targets, and (T, 2) blocked frames per arm.

    Targets are the measured joint values, except for the finger of a blocked gripper: SQUEEZE_DEPTH tighter
    than its measured opening (possibly beyond the closed position, so thin objects are clamped as hard).
    """
    targets = station.joint_values(state)
    held = np.stack([blocked(state[:, 7 * a + 6], action[:, 7 * a + 6]) for a in range(len(ARMS))], axis=1)
    for a, arm in enumerate(ARMS):
        targets[f"{arm}_joint7"] = targets[f"{arm}_joint7"] - SQUEEZE_DEPTH * held[:, a]
    return targets, held


def arm_effort_limits(state: np.ndarray, action: np.ndarray, velocity: np.ndarray) -> np.ndarray:
    """Per frame, the torque each arm joint may use: (T, 6) rad commands, positions and rad/s -> (T, 6) N m.

    The largest torque of the real controller within EFFORT_WINDOW frames, plus EFFORT_MARGIN, capped at the
    motor range.
    """
    torque = np.abs(np.array(REAL_KP) * (action - state) - np.array(REAL_KD) * velocity)
    padded = np.pad(torque, ((EFFORT_WINDOW, EFFORT_WINDOW), (0, 0)), mode="edge")
    envelope = np.max([padded[i:i + len(torque)] for i in range(2 * EFFORT_WINDOW + 1)], axis=0)
    return np.minimum(envelope + np.array(EFFORT_MARGIN), np.array(ARM_MAX_EFFORT))


def frame_steps(capture_t: np.ndarray, dt: float = PHYSICS_DT) -> np.ndarray:
    """Physics step at which each recorded frame is due.  Step 0 starts the lead-in; frames keep their real spacing
    to within half a physics step."""
    steps = np.round((capture_t - capture_t[0] + LEAD_IN_S) / dt).astype(int)
    if (np.diff(steps) <= 0).any():
        raise ValueError("recorded frames are closer together than one physics step")
    return steps


def motion(steps: np.ndarray, values: np.ndarray, dt: float = PHYSICS_DT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Values (T, D) due at physics steps (T,) -> positions, velocities and accelerations (N + 1, D) at every step 0..N.

    Shape-preserving cubic interpolation: it passes through every recorded value, never overshoots between two
    of them and has continuous velocity.  Pauses get an extra knot where the robot has come to rest.  Velocity
    and acceleration are the backward differences a simulator that steps velocity first, then position, needs
    to land on the positions exactly: position[k] = position[k - 1] + dt velocity[k], and likewise velocity.
    """
    pause = np.diff(steps) * dt > PAUSE_S
    rest = steps[:-1][pause] + round(SETTLE_S / dt)
    knots = np.concatenate([[0], steps, rest])                     # the lead-in holds the first value
    knot_values = np.concatenate([values[:1], values, values[1:][pause]])
    order = np.argsort(knots, kind="stable")
    curve = PchipInterpolator(knots[order] * dt, knot_values[order], axis=0)
    position = curve(np.arange(steps[-1] + 1) * dt)
    velocity = np.diff(position, axis=0, prepend=position[:1]) / dt
    return position, velocity, np.diff(velocity, axis=0, prepend=velocity[:1]) / dt


@dataclass
class Reference:
    """Joint targets of one episode on the physics grid, in the order of `joints`."""
    joints: list[str]             # driven joints: per arm six revolute joints and the driven finger joint
    frame_step: np.ndarray        # (T,) physics step of each recorded frame
    position: np.ndarray          # (N + 1, J) rad | m
    velocity: np.ndarray          # (N + 1, J) rad/s | m/s
    feed_forward: np.ndarray      # (N + 1, J) N m, what the motion of step k needs from each arm joint (fingers: 0)
    max_effort: np.ndarray        # (N + 1, J) N m | N, what each drive of the stiff servo may use at each step
    blocked: np.ndarray           # (T, 2) per arm, frames in which the gripper squeezes

    @staticmethod
    def from_episode(episode, station: YamStation, state: np.ndarray | None = None, dt: float = PHYSICS_DT) -> "Reference":
        """`state` replaces the recorded joint states where a calibration has corrected them (T, 14)."""
        state = episode.state if state is None else state
        targets, held = joint_targets(station, state, episode.action)
        joints = list(targets)
        steps = frame_steps(episode.capture_t, dt)
        position, velocity, acceleration = motion(steps, np.stack([targets[j] for j in joints], axis=1), dt)
        # the torque of step k acts on the arm where step k - 1 left it; the second finger mirrors the first
        column = {j: i for i, j in enumerate(joints)}
        column |= {j.replace("joint7", "joint8"): i for j, i in column.items() if j.endswith("joint7")}
        start = np.concatenate([position[:1], position[:-1]])
        needed = inverse_dynamics(station.urdf, *({j: x[:, i] for j, i in column.items()} for x in (start, velocity, acceleration)))
        feed_forward = np.stack([np.zeros(len(position)) if j.endswith("joint7") else needed[j] for j in joints], axis=1)
        limit = np.full((len(episode.state), len(joints)), FINGER_MAX_FORCE)
        for a, arm in enumerate(ARMS):
            cols = [joints.index(f"{arm}_joint{i + 1}") for i in range(6)]
            limit[:, cols] = arm_effort_limits(episode.state[:, 7 * a:7 * a + 6], episode.action[:, 7 * a:7 * a + 6],
                                               velocity[steps][:, cols])
        # each frame's limit holds from the frame before it to the frame after it
        frame = np.clip(np.searchsorted(steps, np.arange(steps[-1] + 1)), 0, len(steps) - 1)
        max_effort = np.maximum(limit[frame], limit[np.maximum(frame - 1, 0)])
        return Reference(joints, steps, position, velocity, feed_forward, max_effort, held)
