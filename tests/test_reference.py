"""Reference calibration: building it from per-episode records, the yaw of the right arm, and the delta fits."""
import json

import numpy as np
import pytest

from grind.calib import head, wrist
from grind.calib.silhouette import RobotModel, render
from grind.robots import reference
from grind.robots.sim_urdf import VENDOR_URDF
from grind.robots.yam import ARMS, STATE_DIM, YamStation

from test_calib import poses, synthetic_wrist_evidence

pytestmark = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")


@pytest.fixture(scope="module")
def station():
    return YamStation()


def test_tracked_reference_is_complete_and_relative():
    ref = reference.load()
    assert set(ref["wrist"]) == set(ARMS) and set(ref["arm"]) == set(ARMS)
    for key in ("gripper", "pad_friction", "servo", "station", "head", "disagreements"):
        assert key in ref
    assert len(ref["station"]["right_base_offset"]) == 3
    T = np.array(ref["head"]["camera"]["T_station_cam"])
    np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
    assert "/home/" not in json.dumps(ref) and "/mnt/" not in json.dumps(ref)


def _record_set(tmp_path, name, fx, offset, rot_deg, wrist_rot):
    d = tmp_path / name
    d.mkdir()
    T = np.eye(4)
    T[:3, :3] = reference.Rotation.from_euler("z", rot_deg, degrees=True).as_matrix()
    T[:3, 3] = [0.03, -0.18, 0.86]
    cam = dict(width=640, height=480, fx=fx, fy=fx, cx=319.5, cy=239.5, k1=0.0, T_station_cam=T.tolist())
    (d / "head.json").write_text(json.dumps(dict(camera=cam, right_base_offset=offset, episodes=[name])))
    corr = dict(rotation_deg=wrist_rot, shift_mm=[0.0, 1.0, 0.0], focal_px=370.0, image_delay_frames=1.0)
    arm = dict(intrinsics=dict(width=640, height=480, fx=370.0, fy=370.0, cx=319.5, cy=239.5, k1=0.0),
               correction=corr, calibrated=dict(scene_matches_used=True))
    (d / "wrist.json").write_text(json.dumps({a: arm for a in ARMS}))
    return d


def test_build_averages_and_reports_disagreements(tmp_path):
    a = _record_set(tmp_path, "a", 600.0, [0.0, 0.17, 0.0], 0.0, [1.0, 0.0, 0.0])
    b = _record_set(tmp_path, "b", 600.0, [0.0, 0.19, 0.0], 4.0, [3.0, 0.0, 0.0])
    ref = reference.build([a, b])
    np.testing.assert_allclose(ref["station"]["right_base_offset"], [0, 0.18, 0], atol=1e-12)
    R = np.array(ref["head"]["camera"]["T_station_cam"])[:3, :3]
    assert reference.Rotation.from_matrix(R).as_euler("zyx", degrees=True)[0] == pytest.approx(2.0, abs=1e-6)
    assert ref["wrist"]["left"]["correction"]["rotation_deg"] == [2.0, 0.0, 0.0]
    text = "\n".join(ref["disagreements"])
    assert "right base offset" in text and "head camera rotation" in text and "left wrist mount rotation" in text
    assert "focal" not in text.split("head camera rotation")[0]


def test_right_base_yaw_turns_the_right_arm_about_its_base(station):
    turned = YamStation(right_base_offset=[0.01, 0.02, 0.0], right_base_yaw=0.1)
    state = poses(1, seed=4)[0]
    a, b = station.link_poses(state), turned.link_poses(state)
    np.testing.assert_allclose(b["right_base"][0, :3, 3], a["right_base"][0, :3, 3] + [0.01, 0.02, 0.0], atol=1e-12)
    np.testing.assert_allclose(b["left_gripper"], a["left_gripper"], atol=1e-12)
    rel = np.linalg.inv(b["right_base"][0]) @ b["right_gripper"][0]
    np.testing.assert_allclose(rel, np.linalg.inv(a["right_base"][0]) @ a["right_gripper"][0], atol=1e-12)
    ang = np.arctan2(b["right_base"][0, 1, 0], b["right_base"][0, 0, 0]) - np.arctan2(a["right_base"][0, 1, 0], a["right_base"][0, 0, 0])
    assert ang == pytest.approx(0.1)
    # the head solver's way of moving the right arm agrees with the station's
    R, t = head.right_turn(np.r_[np.zeros(7), 0.01, 0.02, 0.0, 0.1], station.right_base_origin)
    p = a["right_link3"][0, :3, 3]
    np.testing.assert_allclose(R @ p + t, b["right_link3"][0, :3, 3], atol=1e-12)


def test_head_delta_fit_recovers_a_station_near_the_reference(station, monkeypatch):
    base = head.nominal_camera(station, 640, 480)
    ref = dict(name="synthetic", head=dict(camera=base.to_dict()),
               station=dict(right_base_offset=[0.0, 0.0, 0.0], right_base_yaw=0.0))
    truth = np.array([0.01, -0.008, 0.006, 0.008, -0.006, 0.01, 0.03, 0.004, -0.006, 0.003, 0.015])
    true_cam = head.adjust(base, truth)
    true_station = YamStation(right_base_offset=truth[7:10], right_base_yaw=truth[10])
    model = RobotModel(true_station)
    views = [head.View("synthetic", i, s, render(true_cam, model.triangles(s)), held_out=i % 3 == 2)
             for i, s in enumerate(poses(9, seed=1))]
    monkeypatch.setattr(head, "DELTA_SIGMA", head.DELTA_SIGMA_YAW)
    monkeypatch.setattr(head, "DELTA_STEP", head.DELTA_STEP_YAW)
    p = head.Solver(station, views, head.reference_camera(ref, 640, 480), prior=head.DELTA_SIGMA).solve_delta(log=lambda *_: None)
    rows = head.residuals(YamStation(right_base_offset=p[7:10], right_base_yaw=p[10]), head.adjust(base, p), views)
    held = head.summary([r for r in rows if r["held_out"]])
    assert held["iou"] > 0.97 and held["outline_mean_px"] < 1.0
    np.testing.assert_allclose(p[7:10], truth[7:10], atol=0.006)
    assert p[10] == pytest.approx(truth[10], abs=0.01)


def test_wrist_delta_fit_starts_at_the_reference_and_recovers_the_mount(station):
    truth = np.array([0.012, -0.008, 0.005, 0.0005, -0.0003, 0.0004, 0.04, 0.5])
    ev = synthetic_wrist_evidence(station, truth)
    start = truth + np.array([0.004, -0.003, 0.003, 0.0004, 0.0003, -0.0003, 0.01, 0.3])
    p = wrist.solve(ev, station, use_scene=True, log=lambda *_: None, reference=start)
    held = wrist.residuals(ev, station, p, True)["held_out"]
    assert held["finger_outline_px_median"] < 1.0 and held["epipolar_px_median"] < 0.3
    np.testing.assert_allclose(p[:3], truth[:3], atol=0.003)


def test_wrist_vector_round_trips_the_reference_correction():
    from grind.calib import wrist_refine
    ref = reference.load()
    for arm in ARMS:
        v = reference.wrist_vector(ref, arm)
        assert wrist_refine.correction_record(v) == ref["wrist"][arm]["correction"]
