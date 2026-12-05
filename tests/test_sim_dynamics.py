"""Inverse dynamics of the station model (no simulator)."""
import numpy as np

from grind.robots.yam import YamStation
from grind.sim.dynamics import inverse_dynamics

URDF = YamStation().urdf
JOINTS = [j.name for j in URDF.joints.values() if j.type != "fixed"]
POSE = {j: np.array([0.3 if "joint7" not in j and "joint8" not in j else 0.02]) for j in JOINTS} | \
    {"left_joint2": np.array([1.2]), "left_joint3": np.array([0.9])}
ZERO = {j: np.zeros(1) for j in JOINTS}


def torques(velocity=None, acceleration=None) -> np.ndarray:
    out = inverse_dynamics(URDF, POSE, ZERO | (velocity or {}), ZERO | (acceleration or {}))
    return np.array([out[j][0] for j in JOINTS])


def test_an_arm_at_rest_needs_no_torque():
    np.testing.assert_allclose(torques(), 0.0, atol=1e-12)


def test_the_inertia_seen_by_the_joints_is_symmetric_and_positive():
    M = np.stack([torques(acceleration={j: np.ones(1)}) for j in JOINTS], axis=1)
    np.testing.assert_allclose(M, M.T, atol=1e-9)
    assert np.linalg.eigvalsh(M).min() > 0
    left = [JOINTS.index(f"left_joint{i}") for i in range(1, 7)]
    assert 0.05 < M[left[0], left[0]] < 0.5 and M[left[5], left[5]] < 0.005        # shoulder against tool roll, kg m2
    right = [JOINTS.index(f"right_joint{i}") for i in range(1, 7)]
    np.testing.assert_allclose(M[np.ix_(left, right)], 0.0, atol=1e-12)            # the arms share only the fixed base
    np.testing.assert_allclose(torques(acceleration={"left_joint2": np.full(1, 3.0), "left_joint4": np.full(1, -2.0)}),
                               3.0 * M[:, JOINTS.index("left_joint2")] - 2.0 * M[:, JOINTS.index("left_joint4")], atol=1e-9)


def test_turning_about_the_base_pulls_on_the_shoulder_but_not_on_the_base_joint():
    slow, fast = (torques(velocity={"left_joint1": np.full(1, w)}) for w in (1.0, 2.0))
    assert abs(slow[JOINTS.index("left_joint1")]) < 1e-9          # constant speed about its own axis: no torque
    assert abs(slow[JOINTS.index("left_joint2")]) > 1e-3          # the arm is flung outwards
    np.testing.assert_allclose(fast, 4.0 * slow, atol=1e-9)       # centrifugal: quadratic in the speed
