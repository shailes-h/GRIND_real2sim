"""Camera model and silhouette measures (no data needed)."""
import cv2
import numpy as np

from grind.calib.camera import Camera
from grind.calib.silhouette import boundary_distances, iou, render


def look_down_camera(k1=0.0):
    T = np.eye(4)
    T[:3, :3] = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]      # optical axis along station -z
    T[:3, 3] = [0.1, -0.2, 1.0]
    return Camera(640, 480, 500.0, 500.0, 319.5, 239.5, T, k1)


def test_projection_matches_opencv():
    cam = look_down_camera(k1=-0.12)
    pts = np.random.default_rng(0).uniform([-0.3, -0.5, 0], [0.5, 0.1, 0.3], (50, 3))
    uv, z = cam.project(pts)
    Tcs = np.linalg.inv(cam.T_station_cam)
    ref, _ = cv2.projectPoints(pts, cv2.Rodrigues(Tcs[:3, :3])[0], Tcs[:3, 3], cam.K, np.array([cam.k1, 0, 0, 0.0]))
    np.testing.assert_allclose(uv, ref.reshape(-1, 2), atol=1e-6)
    np.testing.assert_allclose(z, 1.0 - pts[:, 2])


def test_json_round_trip():
    cam = look_down_camera(k1=0.05)
    again = Camera.from_dict(cam.to_dict())
    np.testing.assert_allclose(again.project([[0.2, 0.1, 0.3]])[0], cam.project([[0.2, 0.1, 0.3]])[0])


def test_render_fills_overlapping_triangles_without_holes():
    cam = look_down_camera()
    square = np.array([[[0, 0, 0], [0.2, 0, 0], [0.2, 0.2, 0]], [[0, 0, 0], [0.2, 0.2, 0], [0, 0.2, 0]]], float)
    square[:, :, 1] -= 0.3
    doubled = np.concatenate([square, square + [0.05, 0.05, 0]])          # overlapping pair of squares
    sil = render(cam, doubled)
    assert abs(sil.sum() - (2 * 100 ** 2 - 75 ** 2)) < 450                 # 0.2 m at 1 m and f = 500 is 100 px
    assert sil[cv2.erode(sil.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0].all()
    u, v = np.round(cam.project(doubled.reshape(-1, 3).mean(0))[0]).astype(int)
    assert sil[v, u]
    assert render(cam, doubled, scale=0.5).shape == (240, 320)


def test_back_faces_and_triangles_behind_the_camera_are_skipped():
    cam = look_down_camera()
    tri = np.array([[[0, -0.3, 0], [0.2, -0.3, 0], [0.2, -0.1, 0]]], float)
    assert render(cam, tri).sum() > 0 and render(cam, tri[:, ::-1]).sum() == 0
    assert render(cam, tri + [0, 0, 2.0]).sum() == 0


def test_outline_distance_of_a_shifted_shape_is_the_shift():
    a = np.zeros((200, 200), bool)
    a[50:150, 60:140] = True
    b = np.roll(a, 4, axis=1)
    to_b, to_a = boundary_distances(a, b)
    assert to_b.max() <= 4 and to_a.max() <= 4 and 1.0 < to_b.mean() < 4.0
    assert iou(a, a) == 1.0 and abs(iou(a, b) - 76 / 84) < 1e-9
    assert boundary_distances(a, a)[0].max() == 0
