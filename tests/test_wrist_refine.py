"""Wrist refinement on synthetic sightings of a box rendered from a known mount. Needs the i2rt submodule."""
import numpy as np
import pytest
import trimesh

from grind.calib import wrist, wrist_refine
from grind.calib.silhouette import render
from grind.robots.sim_urdf import VENDOR_URDF
from grind.robots.yam import YamStation
from test_calib import synthetic_wrist_evidence

pytestmark = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")
TRUTH = np.array([0.05, -0.03, 0.01, 0.0005, -0.0003, 0.0004, 0.06, 0.5])     # 3 deg off the station model, 6 % focal


@pytest.fixture(scope="module")
def station():
    return YamStation()


@pytest.fixture(scope="module")
def refiner(station):
    fingers = synthetic_wrist_evidence(station, TRUTH)
    looks_at = []
    for f in range(0, len(fingers.states), 8):                   # where the optical axis meets the table z = 0
        T = wrist_refine.camera_at(station, fingers.states, "left", TRUTH, f, fingers.shape).T_station_cam
        looks_at.append(T[:3, 3] - T[:3, 2] * T[2, 3] / T[2, 2])
    box = trimesh.creation.box((0.05, 0.03, 0.03))
    box.apply_translation(np.median(looks_at, axis=0) + [0, 0, 0.015])
    found = []
    for f in range(len(fingers.states)):
        mask = render(wrist_refine.camera_at(station, fingers.states, "left", TRUTH, f, fingers.shape), box.triangles)
        edge = np.concatenate([mask[0], mask[-1], mask[:, 0], mask[:, -1]])
        if mask.sum() > wrist_refine.MIN_PX and not edge.any() and not mask[wrist.FINGER_ROWS:].any():
            compare = np.ones_like(mask)
            compare[wrist.FINGER_ROWS:] = False
            found.append(wrist_refine.Sighting("box", f, mask, np.asarray(box.triangles), None, compare, held_out=len(found) % 3 == 2))
    assert len(found) >= 9
    start = TRUTH + [0.03, -0.02, 0.01, 0, 0, 0, -0.05, 0]
    return wrist_refine.Refiner(station, None, fingers, found, start)


def test_correction_vector_round_trips_through_the_record(station):
    record = dict(intrinsics=dict(width=640, height=480, fx=1.0, fy=1.0, cx=319.5, cy=239.5, k1=0.0))
    record = wrist_refine.updated(record, station, "right", TRUTH)
    np.testing.assert_allclose(wrist_refine.correction_vector(record["correction"]), TRUTH, atol=2e-5)
    assert record["intrinsics"]["fx"] == pytest.approx(400 * np.exp(TRUTH[6]))
    state = np.zeros(14)
    cam = wrist.wrist_camera({"right": record}, station, state, "right")
    expected = wrist_refine.camera_at(station, state[None], "right", TRUTH, 0, (480, 640))
    np.testing.assert_allclose(cam.T_station_cam, expected.T_station_cam, atol=1e-9)


def test_sighting_residuals_vanish_at_the_true_mount(refiner):
    for s in refiner.sightings:
        assert wrist_refine.outline_px(s, refiner.camera(TRUTH, s)) == 0
        np.testing.assert_allclose(wrist_refine.centroid_offset_px(s, refiner.camera(TRUTH, s)), 0, atol=1e-9)
    off = [np.hypot(*wrist_refine.centroid_offset_px(s, refiner.camera(refiner.start, s))) for s in refiner.sightings]
    assert np.median(off) > 8                                   # the start is visibly wrong in the far field


def test_untouched_until_stops_at_the_first_shift():
    track = dict(frame=[0, 4, 8, 12, 16], shift_px=[0.2, 0.3, None, 0.4, 5.0])
    assert wrist_refine.untouched_until(track) == 7
    assert wrist_refine.untouched_until(dict(frame=[0, 4], shift_px=[0.1, 0.2])) == 4


def test_refinement_recovers_rotation_and_focal(refiner):
    before, p = refiner.residuals(refiner.start), refiner.solve(log=lambda *_: None)
    after = refiner.residuals(p)
    assert refiner.verdict(before, after)[0]
    worse_fingers = {"held_out": after["held_out"] | {
        "finger_outline_px_median": before["held_out"]["finger_outline_px_median"] + 2 * wrist_refine.FINGER_SLACK_PX}}
    assert not refiner.verdict(before, worse_fingers)[0] and not refiner.verdict(before, before)[0]
    one_sided = wrist_refine.Refiner(refiner.station, None, refiner.fingers, refiner.sightings[:3], refiner.start)
    assert one_sided.view_spread_deg() < wrist_refine.MIN_VIEW_SPREAD_DEG and not one_sided.verdict(before, after)[0]
    assert after["held_out"]["object_outline_px_median"] < 1.0 < before["held_out"]["object_outline_px_median"]
    assert after["held_out"]["finger_outline_px_median"] < 1.0 and after["held_out"]["epipolar_px_median"] < 0.3
    np.testing.assert_allclose(p[:3], TRUTH[:3], atol=0.005)            # 0.3 deg
    assert np.exp(p[6]) == pytest.approx(np.exp(TRUTH[6]), rel=0.015)
