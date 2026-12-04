"""Calibration solvers on synthetic evidence rendered from a known answer. Needs the i2rt submodule."""
import numpy as np
import pytest

from grind.calib import head, wrist
from grind.calib.silhouette import RobotModel, cluster_vertices, iou, render
from grind.robots.sim_urdf import VENDOR_URDF
from grind.robots.yam import ARMS, YamStation

pytestmark = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")


@pytest.fixture(scope="module")
def station():
    return YamStation()


def poses(n, seed=0):
    rng = np.random.default_rng(seed)
    state = np.zeros((n, 14))
    for a in (0, 7):
        state[:, a + 0] = rng.uniform(-0.5, 0.5, n)
        state[:, a + 1] = rng.uniform(0.2, 1.6, n)
        state[:, a + 2] = rng.uniform(0.2, 1.4, n)
        state[:, a + 3:a + 6] = rng.uniform(-0.6, 0.6, (n, 3))
        state[:, a + 6] = rng.uniform(0, 1, n)
    return state


def test_simplified_meshes_keep_the_silhouette(station):
    cam = head.nominal_camera(station, 640, 480)
    state = poses(1)[0]
    exact = render(cam, RobotModel(station).triangles(state))
    simple = RobotModel(station, cell=0.002)
    assert sum(len(t) for t in simple.link_triangles.values()) < 0.2 * sum(len(m.faces) for m in station.urdf.meshes.values())
    assert iou(exact, render(cam, simple.triangles(state))) > 0.99
    assert len(cluster_vertices(station.urdf.meshes["left_link5"], 1e-7)) == len(station.urdf.meshes["left_link5"].faces)


def test_adjust_is_identity_at_zero_and_turns_about_the_pivot(station):
    base = head.nominal_camera(station, 640, 480)
    same = head.adjust(base, np.zeros(10))
    np.testing.assert_allclose(same.T_station_cam, base.T_station_cam, atol=1e-12)
    turned = head.adjust(base, np.array([0.1, -0.2, 0.3, 0, 0, 0, 0.2, 0, 0, 0]))
    np.testing.assert_allclose(turned.to_camera(head.PIVOT), base.to_camera(head.PIVOT), atol=1e-12)
    assert turned.fx == pytest.approx(base.fx * np.exp(0.2))
    np.testing.assert_allclose(turned.T_station_cam[:3, :3] @ turned.T_station_cam[:3, :3].T, np.eye(3), atol=1e-12)


def test_clean_mask_drops_cables_and_specks():
    mask = np.zeros((200, 200), bool)
    mask[50:120, 50:120] = True       # a link
    mask[80:83, 120:190] = True       # a cable leaving it
    mask[10:14, 10:14] = True         # a speck
    cleaned = head.clean_mask(mask)
    assert cleaned[60:110, 60:110].all() and not cleaned[80:83, 130:190].any() and not cleaned[:20, :20].any()


def test_head_solver_recovers_a_known_camera_and_arm_spacing(station):
    truth = np.array([0.02, -0.015, 0.01, 0.015, -0.01, 0.03, 0.05, 0.01, 0.02, -0.005])
    base = head.nominal_camera(station, 640, 480)
    true_cam, true_station = head.adjust(base, truth), YamStation(right_base_offset=truth[7:10])
    model = RobotModel(true_station)
    views = [head.View("synthetic", i, s, render(true_cam, model.triangles(s)), held_out=i % 3 == 2)
             for i, s in enumerate(poses(9, seed=1))]
    p = head.Solver(station, views, base).solve(start=np.zeros(10), log=lambda *_: None)
    rows = head.residuals(YamStation(right_base_offset=p[7:10]), head.adjust(base, p), views)
    held = head.summary([r for r in rows if r["held_out"]])
    assert held["iou"] > 0.97 and held["outline_mean_px"] < 1.0
    # focal length and camera distance trade off almost freely with six views: sub-pixel outlines, 3 % focal
    assert head.adjust(base, p).fx == pytest.approx(true_cam.fx, rel=0.04)
    np.testing.assert_allclose(p[7:10], truth[7:10], atol=0.01)
    np.testing.assert_allclose(head.adjust(base, p).T_station_cam[:3, 3], true_cam.T_station_cam[:3, 3], atol=0.04)


def synthetic_wrist_evidence(station, truth, arm="left", n=120, seed=2):
    """A wrist camera with mount/focal/delay `truth` moving along a smooth path over static points on a table."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)[:, None]
    states = np.zeros((n, 14))
    states[:, :6] = [0.0, 0.9, 0.7, -0.3, 0.0, 0.0] + 0.2 * np.sin(2 * np.pi * t * [1.0, 0.7, 1.3, 0.9, 1.1, 0.8] + [0, 1, 2, 3, 4, 5])
    states[:, 6] = 0.5 + 0.5 * np.sin(3 * t[:, 0])
    points = rng.uniform([0.1, -0.4, -0.05], [0.8, 0.4, 0.05], (3000, 3))
    delayed = np.array([np.interp(np.arange(n) - truth[7], np.arange(n), states[:, k]) for k in range(14)]).T
    cam_poses = station.link_poses(delayed)[f"{arm}_camera"] @ wrist.mount(truth)
    model_cam = wrist.camera_in_model_frame(truth, (480, 640))
    pairs, uv = [], []
    for a in range(0, n - 20, 7):
        b = a + 20
        pix = []
        for f in (a, b):
            px, z = model_cam.moved(cam_poses[f]).project(points)
            pix.append((px, z))
        seen = np.all([(z > 0.05) & (px >= 0).all(1) & (px < [640, 480]).all(1) for px, z in pix], axis=0)
        pairs += [(a, b)] * int(seen.sum())
        uv += list(np.stack([pix[0][0][seen], pix[1][0][seen]], axis=1))
    robot = RobotModel(station, cell=0.002)
    frames = np.arange(0, n, 10)
    tris, masks = [], []
    for f in frames:
        T = np.linalg.inv(station.link_poses(states[f])[f"{arm}_camera"][0])
        tri = np.concatenate([robot.triangles(states[f], f"{arm}_tip_{s}") for s in ("left", "right")]) @ T[:3, :3].T + T[:3, 3]
        tris.append(tri)
        masks.append(render(model_cam, tri))
    return wrist.Evidence(arm, (480, 640), frames, masks, tris, states, np.array(pairs), np.array(uv))


def test_wrist_residuals_vanish_at_the_true_mount_and_grow_away_from_it(station):
    truth = np.array([0.012, -0.008, 0.005, 0.002, -0.001, 0.003, 0.04, 0.5])
    ev = synthetic_wrist_evidence(station, truth)
    every = np.arange(len(ev.pairs))
    assert len(every) > 1000 and wrist.scene_is_usable(ev, station)
    assert np.median(wrist.epipolar_px(ev, station, truth, every)) < 0.05
    assert np.median(wrist.epipolar_px(ev, station, np.zeros(8), every)) > 1.0
    fingers = np.arange(len(ev.finger_frames))
    assert wrist.finger_outline_px(ev, truth, fingers).max() == 0
    assert np.median(wrist.finger_outline_px(ev, np.zeros(8), fingers)) > 2.0
    fit_f, fit_m = ev.split(held_out=False)
    held_f, held_m = ev.split(held_out=True)
    assert not set(fit_f) & set(held_f) and len(fit_m) + len(held_m) == len(every)
    assert not {tuple(x) for x in ev.pairs[fit_m]} & {tuple(x) for x in ev.pairs[held_m]}


def test_wrist_solver_recovers_a_known_mount(station):
    truth = np.array([0.012, -0.008, 0.005, 0.0005, -0.0003, 0.0004, 0.04, 0.5])
    ev = synthetic_wrist_evidence(station, truth)
    p = wrist.solve(ev, station, use_scene=True, log=lambda *_: None)
    held = wrist.residuals(ev, station, p, True)["held_out"]
    assert held["finger_outline_px_median"] < 1.0 and held["epipolar_px_median"] < 0.3
    np.testing.assert_allclose(p[:3], truth[:3], atol=0.004)          # 0.25 deg
    np.testing.assert_allclose(p[3:6], truth[3:6], atol=0.001)
    assert np.exp(p[6]) == pytest.approx(np.exp(truth[6]), rel=0.015)
    assert p[7] == pytest.approx(truth[7], abs=0.2)


def test_wrist_camera_pose_follows_the_gripper(station):
    record = {arm: dict(intrinsics=dict(width=640, height=480, fx=400.0, fy=400.0, cx=319.5, cy=239.5, k1=0.0),
                        T_gripper_cam=(np.linalg.inv(station.link_poses(np.zeros(14))[f"{arm}_gripper"][0])
                                       @ station.link_poses(np.zeros(14))[f"{arm}_camera"][0]).tolist()) for arm in ARMS}
    state = poses(1, seed=3)[0]
    for arm in ARMS:
        cam = wrist.wrist_camera(record, station, state, arm)
        np.testing.assert_allclose(cam.T_station_cam, station.link_poses(state)[f"{arm}_camera"][0], atol=1e-9)
