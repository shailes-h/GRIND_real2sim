"""Time base and command mapping of the replay (no simulator)."""
from pathlib import Path

import numpy as np
import pytest

from grind.robots.yam import YamStation
from grind.sim import control

DT = control.PHYSICS_DT


def test_frames_keep_their_real_spacing_after_the_lead_in():
    t = 1000.0 + np.array([0.0, 0.0331, 0.0702, 1.3, 1.3329])
    steps = control.frame_steps(t)
    assert steps[0] == round(control.LEAD_IN_S / DT)
    assert np.abs((steps - steps[0]) * DT - (t - t[0])).max() <= DT / 2


def test_frames_closer_than_a_physics_step_are_refused():
    with pytest.raises(ValueError):
        control.frame_steps(np.array([0.0, 0.0001]))


def test_motion_passes_through_the_recording_and_rests_in_pauses():
    t = np.concatenate([np.arange(5) / 30, 1.5 + np.arange(5) / 30])        # two chunks, a pause between them
    values = np.stack([np.linspace(0.0, 0.9, 10), np.cos(np.arange(10.0))], axis=1)
    steps = control.frame_steps(t)
    position, velocity, acceleration = control.motion(steps, values)
    assert len(position) == steps[-1] + 1
    np.testing.assert_allclose(position[steps], values, atol=1e-12)
    np.testing.assert_allclose(position[:steps[0] + 1], np.tile(values[0], (steps[0] + 1, 1)), atol=1e-12)   # lead-in
    rest = slice(steps[4] + round(control.SETTLE_S / DT), steps[5] + 1)
    np.testing.assert_allclose(position[rest], np.tile(values[5], (rest.stop - rest.start, 1)), atol=1e-12)
    np.testing.assert_allclose(velocity[rest][1:], 0.0, atol=1e-9)
    assert (np.diff(position[:, 0]) >= -1e-12).all()                         # monotone data: no overshoot
    # stepping velocity first and position second lands on every position
    np.testing.assert_allclose(np.cumsum(acceleration, axis=0) * DT, velocity, atol=1e-9)
    np.testing.assert_allclose(position[0] + np.cumsum(velocity, axis=0) * DT, position, atol=1e-12)


def test_a_lagging_free_gripper_is_not_blocked_but_a_held_object_is():
    action = np.concatenate([np.ones(10), np.linspace(1.0, 0.2, 9), np.full(41, 0.2)])
    free = np.concatenate([np.ones(13), np.linspace(1.0, 0.2, 9), np.full(38, 0.2)])          # same motion, 3 frames late
    assert not control.blocked(free, action).any()
    held = np.maximum(free, 0.45)                                                             # stops on an object
    mask = control.blocked(held, action)
    assert mask[25:].all() and not mask[:17].any()
    blip = free.copy()
    blip[40:43] += 0.05                                                                       # shorter than BLOCK_FRAMES
    assert not control.blocked(blip, action).any()


def test_targets_are_the_measured_joints_except_for_a_squeezing_finger():
    station = YamStation()
    state = np.zeros((60, 14))
    state[:, :6] = np.linspace(0.1, 0.6, 60)[:, None]
    state[:, 6] = 0.5                      # left gripper holds something at half opening
    state[:, 13] = 0.8                     # right gripper is free
    action = state.copy()
    action[20:40, 6] = 0.3
    targets, held = control.joint_targets(station, state, action)
    assert sorted(targets) == sorted(f"{arm}_joint{i}" for arm in ("left", "right") for i in range(1, 8))
    np.testing.assert_array_equal(targets["left_joint3"], state[:, 2])
    np.testing.assert_array_equal(held[:, 0], (np.arange(60) >= 20) & (np.arange(60) < 40))
    assert not held[:, 1].any()
    opening = 0.5 * station.finger_stroke
    np.testing.assert_allclose(targets["left_joint7"], opening - control.SQUEEZE_DEPTH * held[:, 0])
    np.testing.assert_allclose(targets["right_joint7"], 0.8 * station.finger_stroke)


def test_finger_drive_matches_the_vendor_gripper():
    # 50 N between the fingers = 100 N on the driven joint, which a target SQUEEZE_DEPTH inside an object exceeds
    assert control.FINGER_MAX_FORCE == 2 * control.CLAMP_FORCE == 100.0
    assert control.FINGER_STIFFNESS * control.SQUEEZE_DEPTH > 2 * control.FINGER_MAX_FORCE
    # motor torque for the clamping force, as the vendor's linear force map computes it
    torque = control.CLAMP_FORCE * control.OPENING_STROKE / control.MOTOR_STROKE
    assert torque == pytest.approx(0.73, abs=0.01)
    assert YamStation().finger_stroke == pytest.approx(control.OPENING_STROKE / 2, abs=0.002)


EPISODE = Path(__file__).resolve().parents[1] / "episodes/bimanual-yam/000826"


@pytest.mark.skipif(not EPISODE.exists(), reason="episode not extracted")
def test_reference_of_a_recorded_episode():
    from grind.data.episode import Episode
    episode, station = Episode(EPISODE), YamStation()
    reference = control.Reference.from_episode(episode, station)
    recorded = station.joint_values(episode.state)
    for j, name in enumerate(reference.joints):
        if not name.endswith("joint7"):
            np.testing.assert_allclose(reference.position[reference.frame_step, j], recorded[name], atol=1e-12)
    assert reference.position.shape == reference.velocity.shape == (reference.frame_step[-1] + 1, 14)
    assert not reference.blocked[:, 0].any() and 50 < reference.blocked[:, 1].sum() < 70     # the right gripper holds the box
    assert np.abs(reference.velocity[:, :6]).max() < 6.0                                     # rad/s, within the motors' range


def test_a_hold_lasts_while_the_command_stays_tighter_than_the_stalled_fingers():
    state = np.concatenate([np.linspace(1.0, 0.4, 7), np.full(53, 0.4)])
    action = np.concatenate([np.linspace(1.0, 0.2, 7), np.full(13, 0.2), np.full(20, 0.38), np.full(20, 0.4)])
    mask = control.blocked(state, action)
    assert mask[10:40].all()               # 0.02 tighter still saturates the force limit
    assert not mask[40:].any()             # command back at the opening: no squeeze
    assert not control.blocked(state, np.minimum(state, 0.38)).any()        # never tight enough to start a hold


def test_effort_limit_is_the_real_controller_torque_plus_margin():
    state = np.zeros((20, 6))
    action = np.zeros((20, 6))
    velocity = np.zeros((20, 6))
    margin, motor = np.array(control.EFFORT_MARGIN), np.array(control.ARM_MAX_EFFORT)
    np.testing.assert_allclose(control.arm_effort_limits(state, action, velocity), np.tile(margin, (20, 1)))
    action[10] = 0.05                       # 4 N m on the large joints, 0.5 N m on the wrist
    limit = control.arm_effort_limits(state, action, velocity)
    w = control.EFFORT_WINDOW
    np.testing.assert_allclose(limit[10 - w:10 + w + 1], np.tile(margin + 0.05 * np.array(control.REAL_KP), (2 * w + 1, 1)))
    np.testing.assert_allclose(limit[[10 - w - 1, 10 + w + 1]], np.tile(margin, (2, 1)))
    velocity[:] = 1.0                       # damping torque counts too
    np.testing.assert_allclose(control.arm_effort_limits(state, state, velocity)[0], margin + np.array(control.REAL_KD))
    action[:] = 1.0                         # far beyond the motors
    np.testing.assert_allclose(control.arm_effort_limits(state, action, 0 * velocity), np.tile(motor, (20, 1)))
