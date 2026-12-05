"""Hardware- and simulator-free parts of the plug_usb scene (grind.tasks.plug_usb, grind.live.calibrate)."""
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from grind.live.calibrate import kabsch
from grind.tasks.plug_usb import assets, measure
from grind.tasks.plug_usb.measure import HUB, TopCamera, fit_top_image, hub_template, model_features, template_points


def test_kabsch_recovers_a_rigid_motion():
    rng = np.random.default_rng(0)
    a = rng.normal(size=(50, 3))
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec([0.1, -0.2, 0.3]).as_matrix()
    T[:3, 3] = [0.01, 0.2, -0.1]
    assert np.allclose(kabsch(a, a @ T[:3, :3].T + T[:3, 3]), T, atol=1e-9)


def test_model_features_follow_the_measured_layout():
    switches, ports = model_features()
    assert len(switches) == len(ports) == HUB["ports"]
    assert np.allclose(np.diff(ports[:, 0]), HUB["pitch"])
    assert np.isclose(HUB["size"][0] / 2 - ports[-1, 0], HUB["end_margin"])     # the plug port is next to the plug end
    assert (ports[:, 1] < switches[:, 1]).all()                                  # ports right of the switches


def test_top_image_fit_recovers_the_hub_pose_and_which_end_is_which():
    lens = dict(fx=600.0, fy=600.0, cx=320.0, cy=240.0)
    T = np.eye(4)                                     # camera 0.9 m above (0.3, -0.25), looking down, image x = -station y
    T[:3, :3] = np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]])
    T[:3, 3] = [0.3, -0.25, 0.9]
    camera = TopCamera(lens, T, table=(0.0, 0.0, 0.0))
    truth = np.array([0.31, -0.26, -1.35])
    loc, value, top = hub_template(step=0.0004, margin=0.02)
    uv = np.round(camera.project(template_points(truth, loc, top, camera.table))).astype(int)
    image = np.full((480, 640), 0.35)
    image[uv[:, 1], uv[:, 0]] = value
    pose, score = fit_top_image(np.repeat(image[..., None], 3, -1) * 200, camera, truth + [0.012, -0.01, 0.08])
    assert score > 0.9
    assert np.abs(pose[:2] - truth[:2]).max() < 0.0015 and abs(pose[2] - truth[2]) < np.radians(1.0)


def test_hub_boxes_leave_every_port_cavity_open_and_cover_the_rest():
    boxes = assets.hub_boxes()
    _, ports = model_features()
    L, W, H = HUB["size"]

    def inside(p):
        return any(np.all(np.abs(p - c) <= s / 2 + 1e-9) for name, c, s in boxes if not name.startswith("switch"))

    for x, y in ports:
        for dz in (0.001, 0.006, 0.012):
            assert not inside(np.array([x, y, H - dz])), "port cavity is blocked"
        assert inside(np.array([x, y, H - assets.PORT_CAVITY[2] - 0.001]))         # it has a floor
    rng = np.random.default_rng(2)
    for p in rng.uniform([-L / 2, -W / 2, 0], [L / 2, W / 2, H], (500, 3)):
        in_port = any(abs(p[0] - x) < assets.PORT_CAVITY[0] / 2 and abs(p[1] - y) < assets.PORT_CAVITY[1] / 2
                      and p[2] > H - assets.PORT_CAVITY[2] for x, y in ports)
        assert inside(p) != in_port


def test_plug_fits_its_port_with_play():
    assert all(s < c for s, c in zip(assets.SHELL[:2], assets.PORT_CAVITY[:2]))
    assert max(c - s for s, c in zip(assets.SHELL[:2], assets.PORT_CAVITY[:2])) < 0.001
    assert assets.SHELL[2] < assets.PORT_CAVITY[2]


def test_shell_is_chamfered_at_the_front_only():
    pts = assets.shell_points()
    front, back = pts[pts[:, 2] == 0], pts[pts[:, 2] == assets.SHELL[2]]
    assert np.allclose(np.abs(back[:, :2]).max(0), np.array(assets.SHELL[:2]) / 2)
    assert np.allclose(np.abs(front[:, :2]).max(0), np.array(assets.SHELL[:2]) / 2 - assets.SHELL_CHAMFER)


def test_cable_shape_reaches_the_start_port():
    target = assets.port_pose(HUB["plug_port"])
    angles = assets.solve_cable(target)
    end = assets.chain_poses(angles, assets.CABLE_ROOT)[-1]
    plug = end @ np.linalg.inv(assets.T_plug_in_end())
    assert np.linalg.norm(plug[:3, 3] - target[:3, 3]) < 0.001
    assert np.allclose(plug[:3, :3], target[:3, :3], atol=0.03)


def test_chain_poses_are_rigid_and_spaced_by_segment_length():
    angles = np.random.default_rng(3).uniform(-0.5, 0.5, (assets.CABLE_SEGMENTS, 2))
    poses = assets.chain_poses(angles, np.eye(4))
    steps = [np.linalg.norm(b[:3, 3] - a[:3, 3]) for a, b in zip(poses, poses[1:])]
    assert np.allclose(steps, assets.CABLE_LENGTH / assets.CABLE_SEGMENTS)
    for T in poses:
        assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
