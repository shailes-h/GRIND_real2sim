"""Scene layout: the pose fitter and the table evidence on synthetic input with a known answer."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
import trimesh

from grind.calib.camera import Camera
from grind.calib.silhouette import render
from grind.robots.sim_urdf import VENDOR_URDF
from grind.robots.yam import YamStation
from grind.data.episode import Episode
from grind.scene import masks as scene_masks
from grind.scene import table as table_module
from grind.scene.fit import Plane, Pose, PoseFitter, fill_holes, quaternion, render_visible, surface_height

from grind.scene.layout import Scene
from grind.scene.spec import ROOT, load_objects

needs_robot = pytest.mark.skipif(not VENDOR_URDF.exists(), reason="third_party/i2rt submodule not checked out")


def top_camera() -> Camera:
    """Like the recorded head camera: 0.88 m above the table, tilted 23 degrees forward."""
    t = np.radians(23)
    R = np.array([[0, -np.cos(t), np.sin(t)], [-1, 0, 0], [0, -np.sin(t), -np.cos(t)]])
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, [0.03, -0.18, 0.88]
    return Camera.centred(640, 480, 580.0, T)


def l_shape() -> np.ndarray:
    """An L-shaped block, 90 x 60 x 20 mm, resting on z = 0: no symmetry, so its yaw is unambiguous."""
    long = trimesh.creation.box((0.09, 0.02, 0.02), trimesh.transformations.translation_matrix((0, -0.02, 0.01)))
    short = trimesh.creation.box((0.02, 0.04, 0.02), trimesh.transformations.translation_matrix((-0.035, 0.01, 0.01)))
    return np.concatenate([long.triangles, short.triangles])


def test_plane_frame_and_ray_intersection():
    plane = Plane(0.02, (0.01, -0.03))
    np.testing.assert_allclose(plane.rotation @ [0, 0, 1], plane.normal, atol=1e-12)
    cam = top_camera()
    points = np.array([[0.3, -0.2, 0.0], [0.5, 0.1, 0.0]])
    points[:, 2] = plane.z(points[:, :2])
    np.testing.assert_allclose(plane.intersect(cam, cam.project(points)[0]), points, atol=1e-9)
    T = Pose(0.3, -0.2, 0.7).matrix(plane)
    np.testing.assert_allclose(T[:3, 2], plane.normal, atol=1e-12)
    q = quaternion(T[:3, :3])
    assert q[0] > 0 and np.linalg.norm(q) == pytest.approx(1)


@pytest.mark.parametrize("truth", [Pose(0.42, -0.31, 0.6, 1.12), Pose(0.33, 0.02, -2.4, 0.91)])
def test_fitter_recovers_pose_and_scale_from_a_rendered_mask(truth):
    cam, plane, tris = top_camera(), Plane(-0.007, (0.0, 0.006)), l_shape()
    mask = render(cam, truth.place(tris, plane), scale=2)
    fitter = PoseFitter(cam, tris, mask, plane)
    found = fitter.fit()
    assert np.hypot(found.x - truth.x, found.y - truth.y) < 0.0007
    assert abs(found.yaw - truth.yaw) < np.radians(0.7)
    assert found.scale == pytest.approx(truth.scale, rel=0.008)
    r = fitter.residuals(found)
    assert r.iou > 0.97 and r.outline_mean_px < 0.3
    fixed = fitter.fit(scale=truth.scale)
    assert fixed.scale == truth.scale and np.hypot(fixed.x - truth.x, fixed.y - truth.y) < 0.0007


def test_a_plane_too_high_is_absorbed_by_a_smaller_scale():
    """The ambiguity of one top-down view: 2 cm of height look like 2 cm / 0.9 m = 2.2 % of size."""
    cam, tris, truth = top_camera(), l_shape(), Pose(0.40, -0.20, 0.3)
    mask = render(cam, truth.place(tris, Plane(0.0)), scale=2)
    fitter = PoseFitter(cam, tris, mask, Plane(0.02))
    found = fitter.fit()
    distance = np.linalg.norm(cam.T_station_cam[:3, 3] - [truth.x, truth.y, 0])
    assert found.scale == pytest.approx(1 - 0.02 / distance, abs=0.006)
    assert fitter.residuals(found).outline_mean_px < 0.4


def test_fitter_ignores_the_part_hidden_by_the_robot():
    cam, plane, tris, truth = top_camera(), Plane(0.0), l_shape(), Pose(0.40, -0.25, 1.0, 1.05)
    mask = render(cam, truth.place(tris, plane), scale=2)
    v, u = np.nonzero(mask)
    robot = np.zeros_like(mask)
    robot[:, :int(np.percentile(u, 25))] = True         # an arm covers a quarter of the object
    fitter = PoseFitter(cam, tris, mask & ~robot, plane, ignore=robot)
    found = fitter.fit()
    assert np.hypot(found.x - truth.x, found.y - truth.y) < 0.001 and found.scale == pytest.approx(truth.scale, rel=0.01)


def test_occluder_hides_the_far_side_only():
    cam = top_camera()
    ball = trimesh.creation.icosphere(3, 0.02).triangles + [0.4, -0.2, 0.02]
    wall = trimesh.creation.box((0.002, 0.2, 0.08)).triangles
    alone = render(cam, ball)
    behind = render_visible(cam, ball, wall + [0.37, -0.2, 0.04])      # wall between the camera and the ball
    in_front = render_visible(cam, ball, wall + [0.43, -0.2, 0.04])
    assert 0 < behind.sum() < 0.8 * alone.sum()
    assert in_front.sum() > 0.97 * alone.sum()


def test_fill_holes_and_surface_height():
    ring = np.zeros((40, 40), bool)
    ring[10:30, 10:30] = True
    ring[15:25, 15:25] = False
    assert fill_holes(ring).sum() == 400
    box = trimesh.creation.box((0.1, 0.1, 0.02)).triangles + [0.3, 0.0, 0.05]
    assert surface_height(box, [0.32, 0.01]) == pytest.approx(0.06)
    assert np.isnan(surface_height(box, [0.5, 0.0]))


# ---------------------------------------------------------------- table

def test_lowest_surface_needs_enough_frames():
    rng = np.random.default_rng(0)
    table = np.column_stack([rng.uniform(0.2, 0.4, (40, 2)), rng.normal(0.030, 0.0005, 40)])
    on_object = np.column_stack([rng.uniform(0.2, 0.4, (20, 2)), rng.normal(0.090, 0.0005, 20)])
    glitch = np.array([[0.3, 0.0, 0.010]] * 3)                     # too short to be a surface
    found = table_module.on_lowest_surface(np.concatenate([on_object, table, glitch]))
    assert len(found) == 40 and np.median(found[:, 2]) == pytest.approx(0.030, abs=0.0005)
    assert len(table_module.on_lowest_surface(glitch)) == 0


@needs_robot
def test_table_height_from_a_pressing_arm():
    station = YamStation()
    hover = np.zeros(14)
    hover[[1, 2, 8, 9]] = [1.2, 1.3, 0.8, 0.9]
    state = np.tile(hover, (60, 1))
    action = state.copy()
    action[20:50, 1] += 0.08                                       # the left arm is told to go lower and does not
    tip = table_module.lowest_tip(station, state[:1], "left")[0]
    assert table_module.lowest_tip(station, action[20:21], "left")[0, 2] < tip[2] - table_module.PRESS_M
    episode = SimpleNamespace(state=state, action=action)
    plane, evidence = table_module.table_plane(episode, station)
    assert plane.height == pytest.approx(tip[2], abs=1e-6) and plane.slope == (0.0, 0.0)
    assert evidence["arm"] == "left" and evidence["pressed"]["right"] is None
    assert evidence["pressed"]["left"]["frames"] == 30
    assert evidence["lowest_tip"]["left"]["clearance_mm"] == pytest.approx(0, abs=0.01)
    with pytest.raises(ValueError):
        table_module.table_plane(SimpleNamespace(state=state, action=state), station)


def test_table_extent_finds_the_sides_in_view_and_leaves_the_others_open():
    cam, plane = top_camera(), Plane(-0.007)
    yaw = np.radians(4.0)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    u, v = (-0.15, 0.75), (-0.62, 0.20)                             # the near side (u = -0.15) is below the image
    corners = np.array([[u[0], v[0]], [u[1], v[0]], [u[1], v[1]], [u[0], v[1]]]) @ R.T
    top = np.column_stack([corners, plane.z(corners)])
    mask = render(cam, np.array([top[[0, 1, 2]], top[[0, 2, 3]], top[[0, 2, 1]], top[[0, 3, 2]]]), scale=2)
    extent = table_module.table_extent(cam, plane, mask, np.zeros_like(mask))
    assert extent["yaw_deg"] == pytest.approx(4.0, abs=0.3)
    sides = extent["sides"]
    assert sides["u_min"] is None
    assert sides["u_max"] == pytest.approx(u[1], abs=0.004)
    assert sides["v_min"] == pytest.approx(v[0], abs=0.004) and sides["v_max"] == pytest.approx(v[1], abs=0.004)
    assert all(abs(a) < 0.5 for a in extent["side_angle_deg"].values())
    np.testing.assert_allclose(extent["corners"]["u_max/v_max"], R @ [u[1], v[1]], atol=0.005)


def test_missed_thin_part_sets_the_yaw_of_a_round_object():
    """A pot whose wire handle the segmentation missed: the outline gives position and size, the image the yaw."""
    cam, plane, truth = top_camera(), Plane(0.0), Pose(0.40, -0.10, 2.2, 0.95)
    body = trimesh.creation.cylinder(0.07, 0.06, sections=64, transform=trimesh.transformations.translation_matrix((0, 0, 0.03)))
    handle = trimesh.creation.box((0.10, 0.004, 0.004), trimesh.transformations.translation_matrix((0.12, 0, 0.05)))
    tris = np.concatenate([body.triangles, handle.triangles])
    mask = render(cam, truth.place(body.triangles, plane), scale=2)
    image = np.full(mask.shape, 200, np.uint8)
    image[render(cam, truth.place(tris, plane), scale=2)] = 60
    fitter = PoseFitter(cam, tris, mask, plane)
    found = fitter.fit()
    assert fitter.has_missed_parts(found)
    assert not PoseFitter(cam, body.triangles, mask, plane).has_missed_parts(found)
    turned = fitter.turn_to_contrast(found, image)
    assert abs(turned.yaw - truth.yaw) < np.radians(1.0)
    assert np.hypot(turned.x - truth.x, turned.y - truth.y) < 0.002 and turned.scale == pytest.approx(truth.scale, rel=0.015)
    assert fitter.residuals(turned).outline_mean_px < 0.5


# ---------------------------------------------------------------- spec, mask cache, recorded data

def test_objects_file_lists_supports_first(tmp_path):
    entry = dict(prompts=["x"], run="runs/r", attempt="attempt-001")
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"objects": [dict(entry, name="pot"), dict(entry, name="ball", on="pot")]}))
    pot, ball = load_objects(good)
    assert ball.support(final=False) == ball.support(final=True) == "pot" and pot.support(final=True) is None
    assert pot.glb == ROOT / "runs/r/attempts/attempt-001/object.glb" and pot.scale_applied == 1.0
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"objects": [dict(entry, name="tin", on_final="pot"), dict(entry, name="pot")]}))
    with pytest.raises(ValueError):
        load_objects(bad)


def test_mask_cache_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    masks = [rng.random((13, 17)) > 0.5 for _ in range(3)]
    packed = scene_masks.pack(masks)
    np.savez(tmp_path / "m.npz", view_shape=packed["shape"], view_masks=packed["masks"])
    np.testing.assert_array_equal(scene_masks.unpack(np.load(tmp_path / "m.npz"), "view"), np.array(masks))
    assert scene_masks.end_frames(800, final=False).tolist() == list(range(scene_masks.END_FRAMES))
    assert scene_masks.end_frames(800, final=True)[-1] == 799


EPISODE = ROOT / "episodes/bimanual-yam/000826"
OBJECTS = ROOT / "scenes/bimanual-yam/000826/objects.json"


def recorded_scene_is_available() -> bool:
    if not (EPISODE / "episode.json").exists() or not (ROOT / "runs/calib/bimanual-yam-000826/wrist.json").exists():
        return False
    return all(o.glb.exists() and scene_masks.mask_file("bimanual-yam/000826", o.name).exists() for o in load_objects(OBJECTS))


@needs_robot
@pytest.mark.skipif(not recorded_scene_is_available(), reason="episode 000826, its calibration, models or masks are absent")
def test_recorded_tin_fits_its_outline_on_the_contact_plane():
    scene = Scene(Episode(EPISODE), load_objects(OBJECTS))
    assert scene.plane_evidence["arm"] == "right" and -0.015 < scene.plane.height < 0.0
    tin = next(o for o in scene.objects if o.name == "tin")
    pose, fitter, plane = scene.fit(tin, final=False, poses={}, free_scale=True)
    r = fitter.residuals(pose)
    assert plane == scene.plane and 0.9 < pose.scale < 1.1
    assert r.iou > 0.88 and r.outline_mean_px < 1.2
    assert scene.track(tin)["moved_frame"] in range(150, 200)       # the tin is picked up around frame 160
