"""Pose and size of a known model from its outline in one calibrated camera.

The model rests on a plane, so its pose has three freedoms (x, y, yaw) plus one uniform scale factor relative
to the size it was built at.  They are found by matching the rendered silhouette to a mask: Nelder-Mead on
the symmetric outline distance (as in `grind.calib.head`), started from every yaw.

One camera cannot separate size from distance: a plane `dh` too high makes the fitted scale `dh / distance to
the camera` too small.  The plane therefore has to come from other evidence (`grind.scene.table`).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import trimesh
from scipy.optimize import minimize

from ..calib.camera import Camera
from ..calib.silhouette import NEAR, boundary, cluster_vertices, distance_to, iou, render

TRUNCATE_PX = 8.0                               # recorded pixels; outline distances are capped here during the search
STEP = np.array([0.004, 0.004, 0.05, 0.02])     # initial simplex: x, y (m), yaw (rad), log scale
COARSE_TRUNCATE_PX = 40.0                       # ... and here while the yaw is still unknown
YAW_STARTS = 12
MAX_ROUNDS = 8                                  # restarts of the fine descent, at most
MIN_GAIN_PX = 0.002                             # ... which end when a restart gains less than this
SLACK_PX = 3.0                                  # camera pixels; model pixels further than this outside the mask are unexplained
MISSED_SHARE = 0.01                             # unexplained pixels, as a share of the mask, that make a missed part
SURROUND_PX = 7                                 # camera pixels; half-size of the neighbourhood a thin part stands out from
CROP_MARGIN_PX = 40                             # camera pixels kept around the mask, at least
MESH_CELL = 0.001                               # m; model vertices are merged on this grid (well under a pixel)
COARSE_CELL = 0.003                             # m; ... and on this one for the coarse descents


@dataclass(frozen=True)
class Plane:
    """z = height + slope . (x, y) in the station frame."""
    height: float
    slope: tuple[float, float] = (0.0, 0.0)

    def z(self, xy: np.ndarray) -> np.ndarray:
        return self.height + np.asarray(xy, float) @ np.asarray(self.slope)

    @property
    def normal(self) -> np.ndarray:
        n = np.array([-self.slope[0], -self.slope[1], 1.0])
        return n / np.linalg.norm(n)

    @property
    def rotation(self) -> np.ndarray:
        """The smallest rotation that turns the station's z axis onto the plane normal."""
        axis = np.cross([0, 0, 1.0], self.normal)
        s = np.linalg.norm(axis)
        return np.eye(3) if s < 1e-12 else cv2.Rodrigues(axis / s * np.arcsin(s))[0]

    def raised(self, dz: float) -> "Plane":
        return replace(self, height=self.height + dz)

    def intersect(self, camera: Camera, uv: np.ndarray) -> np.ndarray:
        """(..., 2) pixels of an undistorted camera -> (..., 3) station-frame points of the plane seen there."""
        uv = np.asarray(uv, float)
        rays = np.concatenate([(uv - [camera.cx, camera.cy]) / [camera.fx, camera.fy], np.ones((*uv.shape[:-1], 1))], -1)
        rays = rays @ camera.T_station_cam[:3, :3].T
        origin = camera.T_station_cam[:3, 3]
        n = np.array([-self.slope[0], -self.slope[1], 1.0])
        return origin + rays * ((self.height - origin @ n) / (rays @ n))[..., None]


@dataclass(frozen=True)
class Pose:
    """A model resting on a plane: origin at station (x, y) on the plane, turned by yaw about the plane normal."""
    x: float
    y: float
    yaw: float
    scale: float = 1.0

    def matrix(self, plane: Plane) -> np.ndarray:
        """4x4 pose of the model origin in the station frame (the scale is not part of it)."""
        c, s = np.cos(self.yaw), np.sin(self.yaw)
        T = np.eye(4)
        T[:3, :3] = plane.rotation @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
        T[:3, 3] = [self.x, self.y, plane.z([self.x, self.y])]
        return T

    def place(self, points: np.ndarray, plane: Plane) -> np.ndarray:
        """(..., 3) model-frame points -> station frame."""
        T = self.matrix(plane)
        return self.scale * points @ T[:3, :3].T + T[:3, 3]


def load_model(glb: Path | str) -> trimesh.Trimesh:
    """An object.glb of the harness as one mesh in the axes it was modelled in: z up, resting on z = 0."""
    scene = trimesh.load(glb, force="scene")
    mesh = scene.to_geometry()
    y_up = mesh.vertices
    return trimesh.Trimesh(np.stack([y_up[:, 0], -y_up[:, 2], y_up[:, 1]], 1), mesh.faces, process=False)


def model_triangles(mesh: trimesh.Trimesh, coarse: bool = False) -> np.ndarray:
    """(N, 3, 3) triangles of the model, simplified for silhouette rendering."""
    return cluster_vertices(mesh, COARSE_CELL if coarse else MESH_CELL)


def render_visible(camera: Camera, triangles: np.ndarray, occluder: np.ndarray | None = None, scale: float = 1.0) -> np.ndarray:
    """Silhouette of `triangles` without what `occluder` triangles hide (painter's algorithm, far to near)."""
    if occluder is None or len(occluder) == 0:
        return render(camera, triangles, scale)
    w, h = round(camera.width * scale), round(camera.height * scale)
    tris = np.concatenate([triangles, occluder])
    value = np.concatenate([np.ones(len(triangles), np.uint8), np.zeros(len(occluder), np.uint8)])
    uv, z = camera.project(tris)
    uv = (uv + 0.5) * scale - 0.5
    keep = (z > NEAR).all(1) & (uv[..., 0].max(1) >= 0) & (uv[..., 0].min(1) < w) & (uv[..., 1].max(1) >= 0) \
        & (uv[..., 1].min(1) < h)
    order = np.flatnonzero(keep)[np.argsort(-z[keep].mean(1))]
    image = np.zeros((h, w), np.uint8)
    for triangle, v in zip(np.round(np.clip(uv[order], -4 * w, 5 * w) * 16).astype(np.int32), value[order].tolist()):
        cv2.fillConvexPoly(image, triangle, v, shift=4)
    return image.astype(bool)


def fill_holes(mask: np.ndarray) -> np.ndarray:
    """The mask with everything its outer outlines enclose (a silhouette has no holes; a segmentation may)."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    return cv2.drawContours(np.zeros(mask.shape, np.uint8), contours, -1, 1, cv2.FILLED).astype(bool)


@dataclass
class Residuals:
    iou: float
    outline_mean_px: float
    outline_median_px: float
    outline_p90_px: float
    half_pixel_scale: float     # the scale change that moves the outline by half a recorded pixel on average

    def to_dict(self) -> dict:
        return {k: round(float(v), 4) for k, v in vars(self).items()}


class PoseFitter:
    """Fits one model to one mask.  `ignore` marks pixels where the outline is not the object's own (the robot
    in front of it); `occluder` are station-frame triangles that may hide part of the model (the pot around
    the ball); `coarse` is a lighter version of the model for the search over yaw.  The mask may be finer than
    the camera's pixel grid; residuals are in camera pixels."""

    def __init__(self, camera: Camera, triangles: np.ndarray, mask: np.ndarray, plane: Plane,
                 ignore: np.ndarray | None = None, occluder: np.ndarray | None = None, coarse: np.ndarray | None = None):
        self.triangles, self.plane, self.occluder = triangles, plane, occluder
        self.coarse = triangles if coarse is None else coarse
        self.res = mask.shape[1] / camera.width
        # work in a window around the mask: every evaluation renders and distance-transforms the whole image
        v, u = np.nonzero(mask)
        lo = np.array([u.min(), v.min()]) / self.res
        hi = np.array([u.max(), v.max()]) / self.res
        margin = np.maximum(CROP_MARGIN_PX, 0.5 * (hi - lo))
        x0, y0 = np.maximum(np.floor(lo - margin), 0).astype(int)
        x1, y1 = np.minimum(np.ceil(hi + margin) + 1, [camera.width, camera.height]).astype(int)
        window = np.s_[round(y0 * self.res):round(y1 * self.res), round(x0 * self.res):round(x1 * self.res)]
        self.window = window
        self.camera = replace(camera, width=int(x1 - x0), height=int(y1 - y0), cx=camera.cx - x0, cy=camera.cy - y0)
        self.mask = mask[window]
        self.valid = np.ones(self.mask.shape, bool) if ignore is None else ~ignore[window]
        self.edge = boundary(self.mask) & self.valid
        self.edge_dist = distance_to(self.edge)
        self.height = float(triangles[..., 2].max())

    def silhouette(self, pose: Pose, coarse: bool = False) -> np.ndarray:
        triangles = self.coarse if coarse else self.triangles
        return render_visible(self.camera, pose.place(triangles, self.plane), self.occluder, self.res)

    def outline_distances(self, pose: Pose, coarse: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Distances (camera pixels) from the model outline to the mask outline and the reverse."""
        edge = boundary(self.silhouette(pose, coarse)) & self.valid
        if not edge.any() or not self.edge.any():
            far = np.full(1, np.hypot(*self.mask.shape))
            return far / self.res, far / self.res
        return self.edge_dist[edge] / self.res, distance_to(edge)[self.edge] / self.res

    def loss(self, pose: Pose, truncate: float = TRUNCATE_PX, coarse: bool = False) -> float:
        to_mask, to_model = self.outline_distances(pose, coarse)
        return 0.5 * float(np.minimum(to_mask, truncate).mean() + np.minimum(to_model, truncate).mean())

    def seed(self, scale: float | None) -> Pose:
        """Position from the mask centroid and, unless given, scale from the mask area; yaw 0."""
        v, u = np.nonzero(self.mask & self.valid)
        centre = (np.array([u.mean(), v.mean()]) + 0.5) / self.res - 0.5
        pose = Pose(0.0, 0.0, 0.0, scale or 1.0)
        for _ in range(3):      # the centroid is seen at about half the model's height
            x, y, _ = self.plane.raised(0.5 * pose.scale * self.height).intersect(self.camera, centre)
            pose = replace(pose, x=float(x), y=float(y))
            if scale is None:
                area = (self.silhouette(pose, coarse=True) & self.valid).sum()
                pose = replace(pose, scale=pose.scale * float(np.sqrt((self.mask & self.valid).sum() / max(area, 1))))
        return pose

    def _descend(self, pose: Pose, free_scale: bool, coarse: bool = False) -> tuple[Pose, float]:
        """Nelder-Mead from `pose`: one short run on the light model, or runs restarted until they stop gaining."""
        truncate = COARSE_TRUNCATE_PX if coarse else TRUNCATE_PX
        n = 4 if free_scale else 3
        x = np.array([pose.x, pose.y, pose.yaw, np.log(pose.scale)])

        def at(q):
            return Pose(q[0], q[1], q[2], float(np.exp(q[3])) if free_scale else pose.scale)

        loss = np.inf
        for _ in range(1 if coarse else MAX_ROUNDS):
            simplex = np.vstack([x[:n], x[:n] + np.diag(STEP[:n])])      # full size again: small ones stall on pixel steps
            r = minimize(lambda q: self.loss(at(np.concatenate([q, x[n:]])), truncate, coarse), x[:n], method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-4, maxfev=150 if coarse else 400))
            x[:n], gain, loss = r.x, loss - r.fun, float(r.fun)
            if gain < MIN_GAIN_PX:
                break
        return at(x), loss

    def fit(self, scale: float | None = None, start: Pose | None = None) -> Pose:
        """Best pose; the scale is searched too unless it is given.  Without `start`, a coarse descent from
        every yaw (light model, far-reaching outline distance) picks the two candidates that are then refined."""
        free = scale is None
        if start is None:
            seed = self.seed(scale)
            yaws = np.arange(YAW_STARTS) * 2 * np.pi / YAW_STARTS
            coarse = [self._descend(replace(seed, yaw=float(a)), free, coarse=True) for a in yaws]
            starts = [p for p, _ in sorted(coarse, key=lambda c: c[1])[:2]]
        else:
            starts = [start if free else replace(start, scale=scale)]
        best, _ = min((self._descend(p, free) for p in starts), key=lambda c: c[1])
        return replace(best, yaw=float((best.yaw + np.pi) % (2 * np.pi) - np.pi))

    def unexplained(self, pose: Pose) -> np.ndarray:
        """Pixels of the model silhouette clearly outside the mask: parts the segmentation missed, if the fit is good."""
        k = 2 * round(SLACK_PX * self.res) + 1
        near_mask = cv2.dilate(self.mask.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
        return self.silhouette(pose) & ~near_mask

    def has_missed_parts(self, pose: Pose) -> bool:
        """Whether the model has parts the mask lacks, be they hidden by the robot or missed by the segmentation."""
        return self.unexplained(pose).sum() > MISSED_SHARE * self.mask.sum()

    def turn_to_contrast(self, pose: Pose, image: np.ndarray) -> Pose:
        """The yaw at which the model's parts outside the mask lie on what stands out in the image.

        A segmentation tends to miss thin parts (the wire handle of a pot), and without them the outline of a
        round object says nothing about its yaw.  Thin parts are still visible as pixels that differ from their
        surroundings, so the model is turned, about its fitted position, to where its unexplained pixels cover
        the most of them.  `image` is the grey view the mask was made from, same pixel grid.
        """
        grey = image[self.window]
        k = 2 * round(SURROUND_PX * self.res) + 1
        contrast = np.abs(grey.astype(np.float32) - cv2.medianBlur(grey, k))

        def score(yaw):
            px = self.unexplained(replace(pose, yaw=float(yaw))) & self.valid
            return float(contrast[px].mean()) if px.sum() > 0.5 * MISSED_SHARE * self.mask.sum() else 0.0

        best = max(np.radians(np.arange(0, 360, 1.0)), key=score)
        best = max(best + np.radians(np.arange(-1, 1.01, 0.1)), key=score)
        return replace(pose, yaw=float((best + np.pi) % (2 * np.pi) - np.pi))

    def residuals(self, pose: Pose) -> Residuals:
        """Model against mask, without the parts of the model that the mask lacks (`unexplained`)."""
        silhouette = self.silhouette(pose)
        compared = self.valid & ~cv2.dilate(self.unexplained(pose).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        edge = boundary(silhouette) & compared
        d = np.concatenate([self.edge_dist[edge], distance_to(edge)[self.edge]]) / self.res
        v, u = np.nonzero(self.edge)
        radius = np.hypot(u - u.mean(), v - v.mean()).mean() / self.res
        return Residuals(iou(silhouette & compared, self.mask & self.valid), d.mean(), np.median(d),
                         np.percentile(d, 90), 0.5 / radius)


def surface_height(triangles: np.ndarray, xy: np.ndarray) -> float:
    """Height of the highest point of station-frame `triangles` straight above or below (x, y); nan if none."""
    a, b, c = (triangles[:, i, :2] for i in range(3))
    d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    ok = np.abs(d) > 1e-15
    d = np.where(ok, d, 1.0)
    p = np.asarray(xy, float) - a
    s = (p[:, 0] * (c[:, 1] - a[:, 1]) - p[:, 1] * (c[:, 0] - a[:, 0])) / d
    t = (p[:, 1] * (b[:, 0] - a[:, 0]) - p[:, 0] * (b[:, 1] - a[:, 1])) / d
    hit = ok & (s >= 0) & (t >= 0) & (s + t <= 1)
    z = triangles[:, 0, 2] + s * (triangles[:, 1, 2] - triangles[:, 0, 2]) + t * (triangles[:, 2, 2] - triangles[:, 0, 2])
    return float(z[hit].max()) if hit.any() else float("nan")


def quaternion(R: np.ndarray) -> list[float]:
    """Rotation matrix -> unit quaternion (w, x, y, z) with w >= 0."""
    q = trimesh.transformations.quaternion_from_matrix(R)
    return (q if q[0] >= 0 else -q).tolist()
