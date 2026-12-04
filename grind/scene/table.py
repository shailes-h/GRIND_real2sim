"""The table in the station frame: its plane from fingertip contact, its extent from the head view.

Height.  The head camera cannot measure the height of the table (see `grind.scene.fit`), and the arm bases need
not stand on the table top.  The robot touches the table, though: where the commanded fingertips stay below
the measured ones while the measured ones stand still, the arm is pressing on a surface (a free arm sags
below its command instead), and forward kinematics gives the height.  The lowest such surface is the table.
The tilt is fitted only when the pressed points are spread widely enough to show it; otherwise the plane is
taken parallel to the station's xy plane.

Extent.  The outer outline of the table mask in the head view (`grind.scene.masks`) is put on the plane;
straight runs of it in two perpendicular directions are the table's sides.  Sides the camera does not see stay
open.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from ..calib.camera import Camera
from ..calib.silhouette import boundary
from ..data.episode import Episode
from ..robots.yam import ARMS, YamStation
from .fit import Plane

PRESS_M = 0.006             # commanded fingertip at least this far below the measured one: pressing
STALL_M = 0.001             # per frame; a pressing fingertip does not move up or down faster than this
SMOOTH = 5                  # frames; median filter on the fingertip heights, and shortest press that counts
CLUSTER_M = 0.006           # pressed frames within this of the lowest ones are on the same surface
MIN_FRAMES = 8              # a surface must be pressed on for this many frames in all
MIN_SPAN_M = 0.30           # pressed points must span this in x and in y for the tilt to be fitted
BIN_M = 0.004               # histogram bin of the side search
MIN_SIDE_M = 0.15           # a side must be seen over this length
BORDER_PX = 8               # camera pixels along the image border where the mask outline is not a table side
SIDE_NAMES = ("u_min", "u_max", "v_min", "v_max")


def lowest_tip(station: YamStation, states: np.ndarray, arm: str) -> np.ndarray:
    """(T, 14) states -> (T, 3) station-frame position of the lowest fingertip point of `arm`."""
    poses = station.link_poses(states)
    points = []
    for side in ("left", "right"):
        link = f"{arm}_tip_{side}"
        p = station.urdf.meshes[link].vertices @ poses[link][:, :3, :3].transpose(0, 2, 1) + poses[link][:, None, :3, 3]
        points.append(p[np.arange(len(p)), p[..., 2].argmin(1)])
    points = np.stack(points, 1)
    return points[np.arange(len(points)), points[..., 2].argmin(1)]


def windows(x: np.ndarray, n: int = SMOOTH) -> np.ndarray:
    """(T,) -> (T, n) the n values centred on each element (edges repeated)."""
    return np.lib.stride_tricks.sliding_window_view(np.pad(x, n // 2, mode="edge"), n)


def median_filter(x: np.ndarray) -> np.ndarray:
    return np.median(windows(x), axis=1)


@dataclass
class Pressed:
    """Frames in which an arm presses its fingertips on a surface."""
    arm: str
    frames: np.ndarray
    points: np.ndarray          # (N, 3) lowest fingertip point in each of the frames


def pressed_frames(episode: Episode, station: YamStation) -> list[Pressed]:
    out = []
    for arm in ARMS:
        measured = lowest_tip(station, episode.state, arm)
        z = median_filter(measured[:, 2])
        commanded = median_filter(lowest_tip(station, episode.action, arm)[:, 2])
        pressing = (z - commanded > PRESS_M) & (np.abs(np.gradient(z)) < STALL_M)
        frames = np.flatnonzero(windows(windows(pressing).all(1)).any(1))      # runs of SMOOTH frames or longer
        out.append(Pressed(arm, frames, np.column_stack([measured[frames, :2], z[frames]])))
    return out


def on_lowest_surface(points: np.ndarray) -> np.ndarray:
    """Of pressed points (N, 3), those on the lowest surface that was pressed on for MIN_FRAMES or longer."""
    order = np.argsort(points[:, 2])
    for i in order:
        cluster = np.abs(points[:, 2] - points[i, 2]) < CLUSTER_M / 2
        if cluster.sum() >= MIN_FRAMES:
            return points[(points[:, 2] < points[cluster, 2].min() + CLUSTER_M) & (points[:, 2] >= points[cluster, 2].min())]
    return points[:0]


def table_plane(episode: Episode, station: YamStation) -> tuple[Plane, dict]:
    """The table plane and the evidence for it (heights in metres, station frame).

    Each arm gives its own estimate; the arm that pressed on the table for longer decides, and the other is
    reported next to it (the two differ when the calibrated height of one arm base is off).
    """
    pressed = {p.arm: on_lowest_surface(p.points) for p in pressed_frames(episode, station)}
    arm = max(pressed, key=lambda a: len(pressed[a]))
    points = pressed[arm]
    if len(points) == 0:
        raise ValueError("no arm presses on a surface for long enough: the table height needs other evidence")
    span = np.ptp(points[:, :2], axis=0)
    if (span > MIN_SPAN_M).all():
        (a, b, h), *_ = np.linalg.lstsq(np.column_stack([points[:, :2], np.ones(len(points))]), points[:, 2], rcond=None)
        plane = Plane(float(h), (float(a), float(b)))
    else:
        plane = Plane(float(np.median(points[:, 2])))
    evidence = dict(
        method="fingertip height while an arm presses on the table (forward kinematics)", arm=arm,
        pressed={a: dict(frames=len(p), xy=np.median(p[:, :2], 0).round(3).tolist(), height=round(float(np.median(p[:, 2])), 4),
                         height_range=[round(float(p[:, 2].min()), 4), round(float(p[:, 2].max()), 4)]) if len(p) else None
                 for a, p in pressed.items()},
        pressed_span_m=span.round(3).tolist(), tilt_fitted=bool((span > MIN_SPAN_M).all()),
        lowest_tip=lowest_tips(episode, station, plane))
    return plane, evidence


def lowest_tips(episode: Episode, station: YamStation, plane: Plane) -> dict:
    """Per arm, the lowest fingertip height of the episode and how it compares with the plane (which no
    fingertip can be below: a clearly negative clearance means the plane or that arm's base height is off)."""
    out = {}
    for arm in ARMS:
        p = lowest_tip(station, episode.state, arm)
        z = median_filter(p[:, 2])
        f = int(z.argmin())
        out[arm] = dict(frame=f, xy=p[f, :2].round(3).tolist(), height=round(float(z[f]), 4),
                        clearance_mm=round(float(z[f] - plane.z(p[f, :2])) * 1000, 1))
    return out


def table_extent(camera: Camera, plane: Plane, table_mask: np.ndarray, ignore: np.ndarray) -> dict:
    """Sides of the table that the head view shows, in a frame turned by `yaw` about the station's z axis.

    `table_mask` may be finer than the camera's pixel grid; `ignore` marks pixels (same grid) whose outline is
    not the table's (the robot).  Returns the turn `yaw_deg` (u = station x turned by it, v likewise from y),
    per side its offset along u or v in metres or None, the angle of each seen side against the common frame,
    the corners where two seen sides meet, and the plane region inside the image (`visible`), which the table
    covers at least wherever no side was found.
    """
    res = table_mask.shape[1] / camera.width
    # a table top is convex: of its hull's outline, the parts that are outline of the mask too are its sides
    # (the rest bridges the robot and whatever else stands on the table's edge in the image)
    hull = cv2.convexHull(cv2.findNonZero(table_mask.astype(np.uint8)))
    hull = cv2.fillConvexPoly(np.zeros(table_mask.shape, np.uint8), hull, 1).astype(bool)
    k = 2 * round(res) + 1
    edge = boundary(hull) & cv2.dilate(boundary(table_mask).astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool) & ~ignore
    m = round(BORDER_PX * res)              # a mask rarely reaches the image border exactly
    edge[:m], edge[-m:], edge[:, :m], edge[:, -m:] = False, False, False, False
    v, u = np.nonzero(edge)
    points = plane.intersect(camera, (np.column_stack([u, v]) + 0.5) / res - 0.5)[:, :2]
    spacing = float(np.median(np.linalg.norm(np.diff(plane.intersect(camera, [[0, 0], [1, 0]]), axis=0), axis=1))) / res
    need = MIN_SIDE_M / spacing             # boundary pixels on a side of the minimum length

    def frame(yaw):
        c, s = np.cos(yaw), np.sin(yaw)
        return points @ np.array([[c, -s], [s, c]])

    def peaks(coordinate):
        """Offsets of the outermost straight runs on either end of one axis (None where there is none)."""
        bins = np.round(coordinate / BIN_M).astype(int)
        count = np.bincount(bins - bins.min())
        count = np.convolve(count, np.ones(3, int), "same")            # a run may straddle two bins
        strong = np.flatnonzero(count >= need)
        if len(strong) == 0:
            return [None, None]
        middle = np.median(coordinate)
        ends = []
        for i, below in ((strong[0], True), (strong[-1], False)):
            near = np.abs(bins - bins.min() - i) <= 1
            offset = float(np.median(coordinate[near]))
            ends.append(offset if (offset < middle) == below else None)
        return ends

    def straightness(yaw):
        uv = frame(yaw)
        total = 0
        for k in range(2):
            bins = np.round(uv[:, k] / BIN_M).astype(int)
            total += float((np.bincount(bins - bins.min()) ** 2).sum())
        return total

    yaws = np.radians(np.arange(-45, 45, 0.25))
    yaw = float(yaws[np.argmax([straightness(a) for a in yaws])]) if len(points) else 0.0
    uv = frame(yaw)
    sides = dict(zip(SIDE_NAMES, peaks(uv[:, 0]) + peaks(uv[:, 1]))) if len(points) else dict.fromkeys(SIDE_NAMES)
    angles = {}
    for name, offset in sides.items():
        if offset is not None:
            k = SIDE_NAMES.index(name) // 2
            on = uv[np.abs(uv[:, k] - offset) < 2 * BIN_M]
            direction = np.linalg.svd(on - on.mean(0))[2][0]
            angles[name] = round(float(np.degrees(np.arctan(direction[k] / direction[1 - k]))), 2)
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    corners = {f"{a}/{b}": (R @ [sides[a], sides[b]]).round(4).tolist()
               for a in SIDE_NAMES[:2] for b in SIDE_NAMES[2:] if sides[a] is not None and sides[b] is not None}
    image_corners = np.array([[0, 0], [camera.width - 1, 0], [camera.width - 1, camera.height - 1], [0, camera.height - 1]])
    return dict(yaw_deg=round(float(np.degrees(yaw)), 2),
                sides={k: None if s is None else round(s, 4) for k, s in sides.items()},
                side_angle_deg=angles, corners=corners,
                visible=plane.intersect(camera, image_corners)[:, :2].round(4).tolist())


def draw_extent(image: np.ndarray, camera: Camera, plane: Plane, extent: dict, colour=(0, 255, 255)) -> None:
    """Draw the found sides of the table into an RGB image of the head view (any enlargement)."""
    res = image.shape[1] / camera.width
    yaw = np.radians(extent["yaw_deg"])
    R = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    for name, offset in extent["sides"].items():
        if offset is None:
            continue
        k = SIDE_NAMES.index(name) // 2
        ends = np.zeros((2, 2))
        ends[:, k], ends[:, 1 - k] = offset, (-2.0, 2.0)
        xy = ends @ R.T
        uv, _ = camera.project(np.column_stack([xy, plane.z(xy)]))
        a, b = ((uv + 0.5) * res - 0.5).round().astype(int).tolist()
        cv2.line(image, a, b, colour, 1, cv2.LINE_AA)
