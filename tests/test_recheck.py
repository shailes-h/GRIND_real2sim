"""Layout recheck on a synthetic pot (a cylinder) with a ball on it, seen from above and by badly posed wrist cameras."""
import numpy as np
import pytest
import trimesh

from grind.calib.camera import Camera
from grind.calib.silhouette import render
from grind.scene import recheck
from grind.scene.fit import Plane, Pose, render_visible

TRUTH = np.array([0.004, -0.003, 0.0, np.log(0.95), np.log(1.2)])       # the real pot against the layout's


def looking_at(eye, target, focal):
    forward = np.subtract(target, eye) / np.linalg.norm(np.subtract(target, eye))
    right = np.cross(forward, [0, 0, 1.0]) if abs(forward[2]) < 0.99 else np.array([1.0, 0, 0])
    right /= np.linalg.norm(right)
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.stack([right, np.cross(forward, right), forward], 1), eye
    return Camera.centred(640, 480, focal, T)


@pytest.fixture(scope="module")
def check():
    pot = trimesh.creation.cylinder(0.07, 0.10, sections=32)
    pot.apply_translation([0, 0, 0.05])
    ball = trimesh.creation.icosphere(2, 0.03)
    ball.apply_translation([0, 0, 0.03])
    plane, pose, ball_pose = Plane(0.0), Pose(0.35, -0.05, 0.3), Pose(0.36, -0.04, 0.0)
    head = looking_at([0.05, -0.2, 0.9], [0.3, -0.2, 0.0], 580.0)
    blank = recheck.Recheck(head, np.ones((480, 640), bool), None, plane, pot.triangles, pose, ball.triangles, ball_pose, True, [])
    real_pot, real_ball = blank.placed(TRUTH)
    views = []
    for k, angle in enumerate(np.radians([200, 230, 260, 290, 215, 275])):
        eye = [0.35 + 0.3 * np.cos(angle), -0.05 + 0.3 * np.sin(angle), 0.25 + 0.02 * k]
        true = looking_at(eye, [0.35, -0.05, 0.08], 390.0)
        believed = recheck.turned(true, np.array([12.0, -9.0]))            # the arm is not where its joints say
        views.append(recheck.WristView(believed, render(true, real_pot), np.ones((480, 640), bool),
                                       render_visible(true, real_ball, real_pot), held_out=k >= 4))
    return recheck.Recheck(head, render(head, real_pot), None, plane, pot.triangles, pose, ball.triangles, ball_pose, True, views)


def test_turned_camera_shifts_the_image():
    camera = looking_at([0, 0, 1.0], [0.3, 0, 0], 400.0)
    point = np.array([[0.3, 0.0, 0.0]])
    moved = recheck.turned(camera, np.array([10.0, -6.0])).project(point)[0] - camera.project(point)[0]
    np.testing.assert_allclose(moved[0], [10.0, -6.0], atol=0.3)


def test_anchoring_removes_the_camera_error_and_the_truth_fits(check):
    at_truth, layout = check.residuals(TRUTH), check.residuals(np.zeros(5))
    assert at_truth["head_outline_px_mean"] < 0.2 and at_truth["wrist_held_out_px_median"] < 1.0
    assert at_truth["wrist_held_out_px_median_unanchored"] > 5          # the camera error alone
    assert layout["wrist_held_out_px_median"] > 3 * at_truth["wrist_held_out_px_median"] + 2


def test_height_and_scale_are_recovered(check):
    q = check.solve("pose+scale+height")
    change = check.change(q)
    assert change["scale_xy"] == pytest.approx(0.95, abs=0.02) and change["height_m"] == pytest.approx(0.10 * 0.95 * 1.2, abs=0.004)
    np.testing.assert_allclose(change["moved_mm"], [4.0, -3.0], atol=2.0)
    before, after = check.residuals(np.zeros(5)), {"pose+scale+height": check.residuals(q)}
    assert recheck.proposed(before, after)[0] == "pose+scale+height"
    assert recheck.proposed(before, {"pose": before})[0] is None
    worse_head = after["pose+scale+height"] | {"head_outline_px_mean": before["head_outline_px_mean"] + 10}
    assert recheck.proposed(before, {"pose+scale": worse_head})[0] is None
