"""Robot silhouettes: rasterise the posed link meshes through a camera and compare them with a mask."""
from __future__ import annotations

import cv2
import numpy as np
import trimesh

from ..robots.yam import YamStation
from .camera import Camera

NEAR = 0.03     # m; triangles closer to the camera than this are not drawn


def cluster_vertices(mesh: trimesh.Trimesh, cell: float) -> np.ndarray:
    """Triangles (N, 3, 3) of the mesh after merging all vertices that share a grid cell of size `cell`.

    The CAD meshes spend most of their triangles on fillets far below one pixel; merging moves a vertex by at
    most half a cell diagonal and cuts the triangle count roughly tenfold at 2 mm.
    """
    _, inverse = np.unique(np.round(mesh.vertices / cell).astype(np.int64), axis=0, return_inverse=True)
    inverse = inverse.ravel()
    vertices = np.zeros((inverse.max() + 1, 3))
    np.add.at(vertices, inverse, mesh.vertices)
    vertices /= np.bincount(inverse)[:, None]
    faces = inverse[mesh.faces]
    faces = faces[(faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])]
    _, first = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)     # keeps the winding of the survivors
    return vertices[faces[first]]


class RobotModel:
    """Station-frame triangles of the whole robot for any state, from (optionally simplified) link meshes."""

    def __init__(self, station: YamStation, cell: float | None = None):
        self.station = station
        meshes = {l: station.urdf.meshes[l] for l in station.robot_links}
        self.link_triangles = {l: m.triangles if cell is None else cluster_vertices(m, cell) for l, m in meshes.items()}

    def triangles(self, state: np.ndarray, prefix: str = "") -> np.ndarray:
        """(14,) state -> (N, 3, 3) triangles in the station frame, of the links whose name starts with `prefix`."""
        poses = self.station.link_poses(state)
        return np.concatenate([tris @ poses[l][0, :3, :3].T + poses[l][0, :3, 3]
                               for l, tris in self.link_triangles.items() if l.startswith(prefix)])


def render(camera: Camera, triangles: np.ndarray, scale: float = 1.0) -> np.ndarray:
    """Boolean silhouette (H*scale, W*scale) of station-frame triangles."""
    w, h = round(camera.width * scale), round(camera.height * scale)
    uv, z = camera.project(triangles)
    uv = (uv + 0.5) * scale - 0.5
    a, b = uv[:, 1] - uv[:, 0], uv[:, 2] - uv[:, 0]
    front = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0] < 0       # closed meshes: the front faces alone cover the silhouette
    keep = front & (z > NEAR).all(1) & (uv[..., 0].max(1) >= 0) & (uv[..., 0].min(1) < w) \
        & (uv[..., 1].max(1) >= 0) & (uv[..., 1].min(1) < h)
    image = np.zeros((h, w), np.uint8)
    # 1/16 px fixed-point vertices: rounding to whole pixels would add +-0.5 px of outline noise.
    # One call per triangle: cv2.fillPoly on many polygons fills by the even-odd rule and punches holes.
    for triangle in np.round(np.clip(uv[keep], -4 * w, 5 * w) * 16).astype(np.int32):
        cv2.fillConvexPoly(image, triangle, 1, shift=4)
    return image.astype(bool)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    return float((a & b).sum() / max(1, (a | b).sum()))


def boundary(mask: np.ndarray) -> np.ndarray:
    """Boundary pixels of a mask, without those on the image border (where the image, not the object, ends)."""
    m = mask.astype(np.uint8)
    edge = (m - cv2.erode(m, np.ones((3, 3), np.uint8))).astype(bool)
    edge[[0, -1], :] = False
    edge[:, [0, -1]] = False
    return edge


def distance_to(edge: np.ndarray) -> np.ndarray:
    """Per pixel, the distance in pixels to the nearest True pixel of `edge` (large if there is none)."""
    if not edge.any():
        return np.full(edge.shape, float(np.hypot(*edge.shape)), np.float32)
    return cv2.distanceTransform((~edge).astype(np.uint8), cv2.DIST_L2, 5)


def boundary_distances(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Distances from each boundary pixel of `a` to the boundary of `b`, and the reverse."""
    ea, eb = boundary(a), boundary(b)
    return distance_to(eb)[ea], distance_to(ea)[eb]
