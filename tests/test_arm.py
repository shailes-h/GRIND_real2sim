"""Arm corrections (joint offsets, sag under gravity) on a synthetic arm with known errors. Needs the i2rt submodule."""
import json
from dataclasses import replace

import numpy as np
import pytest
import trimesh

from grind.calib import arm, head, wrist, wrist_refine
from grind.calib.silhouette import RobotModel, render
from grind.robots.sim_urdf import VENDOR_URDF
from grind.robots.yam import YamStation
from test_calib import synthetic_wrist_evidence

pytestmark = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")
MOUNT = np.array([0.02, -0.01, 0.01, 0.0, 0.0, 0.0, 0.03, 0.0])
OFFSETS = np.radians([0.5, 1.5, -1.0, 2.0, -1.0])       # joints 1-5
SAG = np.radians([0.15, 0.2, 0.3])                      # per Nm, joints 2-4


@pytest.fixture(scope="module")
def station():
    return YamStation()


@pytest.fixture(scope="module")
def fitter(station):
    """Images of the arm as it really stood; the readings lack the offsets and the sag."""
    seen = synthetic_wrist_evidence(station, MOUNT)
    true = seen.states
    correction = np.zeros(6)
    for _ in range(4):                                  # readings r with r + offsets + sag * torque(r) = true
        recorded = true.copy()
        recorded[:, :6] -= correction
        torque = arm.Gravity(station).torques(recorded)[:, :6]
        correction = np.r_[OFFSETS, 0] + np.r_[0, SAG, 0, 0] * torque
    looks_at = []
    for f in range(0, len(true), 8):
        T = wrist_refine.camera_at(station, true, "left", MOUNT, f, seen.shape).T_station_cam
        looks_at.append(T[:3, 3] - T[:3, 2] * T[2, 3] / T[2, 2])
    box = trimesh.creation.box((0.05, 0.03, 0.03))
    box.apply_translation(np.median(looks_at, axis=0) + [0, 0, 0.015])
    found = []
    for f in range(0, len(true), 4):
        mask = render(wrist_refine.camera_at(station, true, "left", MOUNT, f, seen.shape), box.triangles)
        if mask.sum() > wrist_refine.MIN_PX and not mask[wrist.FINGER_ROWS:].any():
            compare = np.ones_like(mask)
            compare[wrist.FINGER_ROWS:] = False
            found.append(wrist_refine.Sighting("box", f, mask, np.asarray(box.triangles), None, compare, held_out=len(found) % 3 == 2))
    assert len(found) >= 6
    camera = head.nominal_camera(station, 640, 480)
    robot = RobotModel(station, cell=0.002)
    views = [head.View("synthetic", f, recorded[f], render(camera, robot.triangles(true[f])), held_out=k % 3 == 2)
             for k, f in enumerate(range(0, len(true), 20))]
    refiner = wrist_refine.Refiner(station, None, replace(seen, states=recorded), found, MOUNT)
    return arm.ArmFitter(station, camera, views, refiner, "offsets+sag")


def test_gravity_torque_is_the_slope_of_the_potential_energy(station):
    rng = np.random.default_rng(0)
    state = rng.uniform(-1, 1, 14)
    gravity = arm.Gravity(station)

    def energy(s):
        poses = station.link_poses(s)
        return sum(m * arm.G * (poses[l][0, :3, :3] @ c + poses[l][0, :3, 3])[2] for l, (m, c) in station.urdf.inertials.items())

    torque = gravity.torques(state)[0]
    for k in range(14):
        step = np.zeros(14)
        step[k] = 1e-5
        slope = (energy(state + step) - energy(state - step)) / 2e-5
        assert torque[k] == pytest.approx(0.0 if k % 7 == 6 else -slope, abs=1e-5)
    assert np.abs(torque[1:3]).max() > 1.0              # shoulder and elbow carry the arm


def test_corrected_states_follow_the_record(station, tmp_path):
    states = np.random.default_rng(1).uniform(-1, 1, (5, 14))
    zero = dict(joint_offset_deg=[0.0] * 6, sag_deg_per_nm=[0.0] * 6)
    record = dict(left=zero | dict(joint_offset_deg=[0, 1.0, 0, 0, 0, 0]), right=zero | dict(sag_deg_per_nm=[0, 0, 0.2, 0, 0, 0]))
    out = arm.corrected(station, states, record)
    expected = states.copy()
    expected[:, 1] += np.radians(1.0)
    expected[:, 9] += np.radians(0.2) * arm.Gravity(station).torques(states)[:, 9]
    np.testing.assert_allclose(out, expected, atol=1e-12)
    np.testing.assert_array_equal(arm.corrected(station, states, dict(left=zero, right=zero)), states)
    (tmp_path / "arm.json").write_text(json.dumps({k: v | dict(accepted=None, models={}) for k, v in record.items()}))
    assert arm.load(tmp_path / "arm.json") == record


def test_every_arm_parameter_shows_in_the_evidence(fitter):
    truth = np.concatenate([MOUNT, OFFSETS, SAG])
    at_truth = fitter.residuals(truth)
    for part in ("fit", "held_out"):
        assert at_truth[part]["object_outline_px_median"] < 0.3 and at_truth[part]["head_outline_px_mean"] < 0.3
    before = fitter.residuals(fitter.start)
    assert before["held_out"]["object_outline_px_median"] > 5 and before["held_out"]["head_outline_px_mean"] > 1
    best = fitter.loss(truth, 15.0)
    assert best < 0.5 * fitter.loss(fitter.start, 15.0)
    for k in range(8, len(truth)):                      # one degree, or one degree at 5 Nm, away from the truth
        off = truth.copy()
        off[k] += np.radians(1.0) if k < 13 else np.radians(0.2)
        assert fitter.loss(off, 15.0) > best + 0.2, k


def test_verdict_needs_better_objects_and_no_worse_head(fitter):
    before, after = fitter.residuals(fitter.start), fitter.residuals(np.concatenate([MOUNT, OFFSETS, SAG]))
    assert fitter.verdict(before, before, after)[0]
    assert not fitter.verdict(before, after, after)[0]              # a refitted mount alone does as well
    worse_head = {"held_out": after["held_out"] | {"head_outline_px_mean": before["held_out"]["head_outline_px_mean"] + 1}}
    assert not fitter.verdict(before, before, worse_head)[0]
    assert fitter.arm_correction(np.r_[MOUNT, OFFSETS, -SAG])[1].min() == 0     # sag never lifts the arm
