"""Metric layout of an episode's scene: the table and every object's pose at the first and at the last frame.

    python -m grind.scene.layout episodes/bimanual-yam/000826 --objects scenes/bimanual-yam/000826/objects.json

needs the head and wrist calibration of the episode (`grind.calib`), the object models listed in objects.json
(`grind.scene.spec`) and their cached masks (`grind.scene.masks`, the GPU step).  It writes, under
runs/scenes/<robot>-<episode>/, overlays of every fit and `layout.json`:

    episode       uid
    calibration   paths of the head and wrist calibration used
    table         plane {height, slope, normal}: z = height + slope . (x, y); evidence (`grind.scene.table`);
                  extent (sides seen by the head camera, see `table_extent`); surroundings (note from objects.json)
    objects[]     name, run, attempt, glb, scale_applied / scale_from (history from objects.json)
      scale       size of the real object relative to the model as built: fitted factor at the first frame and
                  what limits it (outline: half a pixel of outline; table_height; calibration: assumed)
      initial     pose of the model as built (scale 1) in the first frames: support (table or object it rests
      final       on), position (m) and quaternion_wxyz of the model origin in the station frame, yaw_deg about
                  the plane normal, residuals {iou, outline_*_px in recorded pixels}.  `final`: the last frames
      wrist_check per arm, frames before the object moves in which the wrist camera sees it: offset of the mask
                  centroid from where the initial pose puts it (px, and mm at the object's distance), IoU;
                  table_height_probe: that offset for other table heights (`Scene.height_probe`)
      track       per segmented head frame: SAM score, mask centroid (px), area (px), axis_deg (long axis in
                  the image, 0-180), hidden (share of the outline next to the robot) and shift_px (how far the
                  visible outline is from the initial one); moved_frame: first segmented frame in which the
                  object has moved, still_until: last one before it in which it was seen in place

All positions are in the station frame (left arm base; metres).  The model origin is the point the model was
built around: on its underside, z up (see each run's workspace/object.py).  A sphere's yaw is arbitrary.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..calib import head
from ..calib.camera import Camera
from ..calib.silhouette import RobotModel, boundary, boundary_distances, distance_to, iou, render
from ..calib.wrist import slow_frames, wrist_camera
from ..data.episode import Episode
from ..robots.yam import ARMS
from . import masks as scene_masks
from .fit import Plane, Pose, PoseFitter, fill_holes, load_model, model_triangles, quaternion, render_visible, surface_height
from .spec import ROOT, ObjectSpec, load_objects, scene_dir
from .table import draw_extent, table_extent, table_plane

ROBOT_MARGIN_PX = 5             # camera pixels around the rendered robot where an outline is not trusted
MOVED_PX = 4.0                  # the visible outline is this far from the initial one: the object has moved
SIZE_RATIO = 2.5                # a mask this many times larger or smaller than the initial one is not the object
MOVED_RUN = 3                   # ... in this many segmented frames in a row
TABLE_HEIGHT_SIGMA_M = 0.003    # spread of the pressed fingertip heights
CALIBRATION_SCALE_SIGMA = 0.01  # assumed metric error of the head camera at table height
WRIST_FRAMES = 6                # frames per arm in the wrist check
WRIST_MIN_PX = 600              # the object must cover this much of the wrist image
BORDER_PX = 4
PROBE_M = np.arange(-0.03, 0.0301, 0.005)      # table height shifts tried by the wrist views


def relative(path: Path) -> str:
    return str(path.resolve().relative_to(ROOT))


def centroid(mask: np.ndarray) -> np.ndarray:
    """(x, y) of a mask's centre of area in pixels."""
    return np.argwhere(mask).mean(0)[::-1]


def grown(mask: np.ndarray, px: float) -> np.ndarray:
    k = 2 * round(px) + 1
    return cv2.dilate(mask.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)


class Scene:
    """Everything the fits share: calibration, robot model, table plane and the cached masks."""

    def __init__(self, episode: Episode, objects: list[ObjectSpec]):
        self.episode, self.objects = episode, objects
        self.uid = episode.meta["uid"]
        self.calib_dir = head.OUT_DIR / self.uid.replace("/", "-")
        self.camera, self.station = head.load(self.calib_dir / "head.json")
        self.wrist = json.loads((self.calib_dir / "wrist.json").read_text())
        self.robot = RobotModel(self.station, cell=0.002)
        self.plane, self.plane_evidence = table_plane(episode, self.station)
        self.masks = {o.name: scene_masks.load_masks(self.uid, o.name) for o in objects}
        models = {o.name: load_model(o.glb) for o in objects}
        self.triangles = {name: model_triangles(m) for name, m in models.items()}
        self.coarse = {name: model_triangles(m, coarse=True) for name, m in models.items()}

    def robot_zone(self, camera: Camera, states: np.ndarray, res: float = 1.0) -> np.ndarray:
        """Pixels within ROBOT_MARGIN_PX of the robot in any of the states (res = image pixels per camera pixel)."""
        seen = np.zeros((round(camera.height * res), round(camera.width * res)), bool)
        for state in np.atleast_2d(states):
            seen |= render(camera, self.robot.triangles(state), res)
        return grown(seen, ROBOT_MARGIN_PX * res)

    def support(self, spec: ObjectSpec, final: bool, poses: dict, xy: np.ndarray) -> tuple[Plane, np.ndarray | None]:
        """The plane an object rests on at (x, y) and the triangles of the object it rests on (None: the table)."""
        name = spec.support(final)
        if name is None:
            return self.plane, None
        below = poses[name].place(self.triangles[name], self.plane)
        return self.plane.raised(surface_height(below, xy) - self.plane.z(xy)), below

    def fit(self, spec: ObjectSpec, final: bool, poses: dict, free_scale: bool,
            start: Pose | None = None) -> tuple[Pose, PoseFitter, Plane]:
        """Pose of one object in the `initial` or `final` view; `poses` holds the objects fitted before it."""
        view = "final" if final else "initial"
        frames, _, (mask,) = self.masks[spec.name][view]
        if not mask.any():
            raise ValueError(f"{spec.name}: no mask in the {view} view; check its prompts")
        res = mask.shape[1] / self.camera.width
        zone = self.robot_zone(self.camera, self.episode.state[frames], res)
        v, u = np.nonzero(mask)
        xy = self.plane.intersect(self.camera, (np.array([u.mean(), v.mean()]) + 0.5) / res - 0.5)[:2]
        for _ in range(1 if spec.support(final) is None else 2):      # a support's height depends on where the object is
            plane, below = self.support(spec, final, poses, xy if start is None else [start.x, start.y])
            fitter = PoseFitter(self.camera, self.triangles[spec.name], mask if below is not None else fill_holes(mask),
                                plane, zone, below, self.coarse[spec.name])
            start = fitter.fit(None if free_scale else 1.0, start)
        if spec.thin_parts and fitter.has_missed_parts(start):
            grey = cv2.cvtColor(scene_masks.end_image(self.episode, final), cv2.COLOR_RGB2GRAY)
            start = fitter.turn_to_contrast(start, grey)
        return start, fitter, plane

    def pose_record(self, spec: ObjectSpec, final: bool, pose: Pose, fitter: PoseFitter, plane: Plane) -> dict:
        T = pose.matrix(plane)
        frames = self.masks[spec.name]["final" if final else "initial"][0]
        return dict(frames=[int(frames[0]), int(frames[-1])], support=spec.support(final) or "table",
                    position=T[:3, 3].round(5).tolist(), quaternion_wxyz=np.round(quaternion(T[:3, :3]), 6).tolist(),
                    yaw_deg=round(float(np.degrees(pose.yaw)), 2), residuals=fitter.residuals(pose).to_dict())

    def track(self, spec: ObjectSpec) -> dict:
        """Where the head camera sees the object over the episode (see the module docstring)."""
        frames, scores, masks = self.masks[spec.name]["head_image"]
        initial = self.masks[spec.name]["initial"][2][0]
        to_initial = distance_to(boundary(cv2.resize(initial.astype(np.uint8), masks[0].shape[::-1]) > 0))
        rows = dict(frame=[], score=[], centroid=[], area=[], axis_deg=[], hidden=[], shift_px=[])
        size = initial.sum() / (initial.shape[1] / masks.shape[2]) ** 2
        for f, score, mask in zip(frames.tolist(), scores.tolist(), masks):
            if not size / SIZE_RATIO < mask.sum() < size * SIZE_RATIO:
                continue                # not found, or the prompt found something else
            edge = boundary(mask)
            near_robot = edge & self.robot_zone(self.camera, self.episode.state[f])
            own = edge & ~near_robot
            v, u = np.nonzero(mask)
            centred = np.column_stack([u - u.mean(), v.mean() - v])      # image y is down
            axis = np.linalg.svd(centred, full_matrices=False)[2][0]
            rows["frame"].append(f)
            rows["score"].append(round(score, 3))
            rows["centroid"].append([round(float(u.mean()), 1), round(float(v.mean()), 1)])
            rows["area"].append(int(mask.sum()))
            rows["axis_deg"].append(round(float(np.degrees(np.arctan2(axis[1], axis[0])) % 180), 1))
            rows["hidden"].append(round(float(near_robot.sum() / max(edge.sum(), 1)), 2))
            rows["shift_px"].append(round(float(to_initial[own].mean()), 2) if own.any() else None)
        moved = np.array([s is not None and s > MOVED_PX for s in rows["shift_px"]])
        runs = np.flatnonzero(np.convolve(moved, np.ones(MOVED_RUN), "valid") == MOVED_RUN)
        moved_frame = rows["frame"][runs[0]] if len(runs) else None
        still = [f for f, s in zip(rows["frame"], rows["shift_px"])
                 if s is not None and s <= MOVED_PX and (moved_frame is None or f < moved_frame)]
        return dict(moved_frame=moved_frame, still_until=still[-1] if still else None, **rows)

    def wrist_state(self, arm: str, frame: int) -> np.ndarray:
        """The robot state a wrist image of `frame` shows: the image lags the joint state."""
        t = np.clip(frame - self.wrist[arm]["correction"]["image_delay_frames"], 0, len(self.episode) - 1)
        lo = int(t)
        hi = min(lo + 1, len(self.episode) - 1)
        return self.episode.state[lo] + (t - lo) * (self.episode.state[hi] - self.episode.state[lo])

    def wrist_check(self, spec: ObjectSpec, pose: Pose, plane: Plane, below: np.ndarray | None, moved_frame: int | None,
                    out: Path) -> dict:
        """The initial pose against the wrist cameras, in frames before the object moves."""
        tris = self.triangles[spec.name]
        placed = pose.place(tris, plane)
        slow = set(slow_frames(self.episode).tolist())
        report, tiles = {}, []
        for arm in ARMS:
            frames, scores, masks = self.masks[spec.name][f"{arm}_image"]
            rows, views = [], []
            for f, score, mask in zip(frames.tolist(), scores.tolist(), masks):
                if score == 0 or f not in slow or (moved_frame is not None and f >= moved_frame) or mask.sum() < WRIST_MIN_PX:
                    continue
                state = self.wrist_state(arm, f)
                camera = wrist_camera(self.wrist, self.station, state, arm)
                expected = render_visible(camera, placed, below)
                clear = ~self.robot_zone(camera, state)
                clear[[0, -1], :] = clear[:, [0, -1]] = False
                clear = ~grown(~clear, BORDER_PX)
                if expected.sum() < WRIST_MIN_PX or (boundary(mask) & ~clear).sum() > 0.15 * boundary(mask).sum() \
                        or (boundary(expected) & ~clear).sum() > 0.15 * boundary(expected).sum():
                    continue            # cut by the image border or the fingers: its centroid says little
                offset = centroid(mask) - centroid(expected)
                distance = float(np.linalg.norm(placed.reshape(-1, 3).mean(0) - camera.T_station_cam[:3, 3]))
                d = np.concatenate(boundary_distances(expected, mask))
                rows.append(dict(frame=f, offset_px=offset.round(1).tolist(), offset_norm_px=round(float(np.hypot(*offset)), 1),
                                 offset_mm=round(float(np.hypot(*offset)) * distance / camera.fx * 1000, 1),
                                 iou=round(iou(expected, mask), 3), outline_median_px=round(float(np.median(d)), 1),
                                 distance_m=round(distance, 3)))
                views.append((camera, mask, expected))
            pick = slice(None, None, max(1, len(rows) // WRIST_FRAMES))
            rows, views = rows[pick][:WRIST_FRAMES], views[pick][:WRIST_FRAMES]
            images = self.episode.frames(f"{arm}_image", [r["frame"] for r in rows])
            for row, (_, mask, expected), image in zip(rows, views, images):
                image = image.copy()
                image[boundary(mask)] = (255, 0, 255)
                image[boundary(expected)] = (0, 255, 0)
                cv2.putText(image, f"{arm} {row['frame']}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                tiles.append(image)
            report[arm] = dict(frames=rows)
            if rows:
                report[arm].update(offset_px_median=float(np.median([r["offset_norm_px"] for r in rows])),
                                   offset_mm_median=float(np.median([r["offset_mm"] for r in rows])),
                                   iou_median=float(np.median([r["iou"] for r in rows])))
                if below is None:
                    report[arm]["table_height_probe"] = self.height_probe(tris, pose, plane, views)
        if tiles:
            cv2.imwrite(str(out), cv2.cvtColor(np.concatenate(tiles[:2 * WRIST_FRAMES], 1), cv2.COLOR_RGB2BGR))
        return report

    def height_probe(self, tris: np.ndarray, pose: Pose, plane: Plane, views: list) -> dict:
        """What table height the wrist views prefer.  Sliding the object along the head camera's line of sight
        onto a higher or lower plane (and resizing it with its distance) leaves the head view unchanged but moves
        the object in the wrist views; the mean centroid offset there is smallest at the height they agree with."""
        eye = self.camera.T_station_cam[:3, 3]
        origin = pose.matrix(plane)[:3, 3]
        offsets = []
        for dz in PROBE_M:
            t = (origin[2] + dz - eye[2]) / (origin[2] - eye[2])
            x, y, _ = eye + t * (origin - eye)
            placed = Pose(x, y, pose.yaw, pose.scale * t).place(tris, plane.raised(dz))
            offsets.append(np.mean([np.hypot(*(centroid(mask) - centroid(render(camera, placed)))) for camera, mask, _ in views]))
        return dict(shift_mm=(PROBE_M * 1000).round().tolist(), offset_px=np.round(offsets, 1).tolist(),
                    best_shift_mm=float(PROBE_M[int(np.argmin(offsets))] * 1000))

    def overlay(self, final: bool, fits: dict, extent: dict, out: Path) -> None:
        """Mask outlines (magenta), model outlines (green), the robot zone (blue) and the table sides (yellow)."""
        view = "final" if final else "initial"
        image = scene_masks.end_image(self.episode, final).copy()
        res = image.shape[1] / self.camera.width
        frames = scene_masks.end_frames(len(self.episode), final)
        image[boundary(self.robot_zone(self.camera, self.episode.state[frames], res))] = (0, 128, 255)
        draw_extent(image, self.camera, self.plane, extent)
        for name, (pose, fitter, plane) in fits.items():
            image[boundary(self.masks[name][view][2][0])] = (255, 0, 255)
            placed = pose.place(self.triangles[name], plane)
            image[boundary(render_visible(self.camera, placed, fitter.occluder, res))] = (0, 255, 0)
        cv2.imwrite(str(out), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))


def build(episode: Episode, objects_file: Path, log=print) -> dict:
    spec_file = json.loads(objects_file.read_text())
    scene = Scene(episode, load_objects(objects_file))
    out = scene_dir(scene.uid)
    out.mkdir(parents=True, exist_ok=True)
    camera, plane = scene.camera, scene.plane
    log(f"table height {plane.height * 1000:.1f} mm (pressed by the {scene.plane_evidence['arm']} arm)")

    _, _, (table_mask,) = scene_masks.load_masks(scene.uid, scene_masks.TABLE)["initial"]
    res = table_mask.shape[1] / camera.width
    first = scene_masks.end_frames(len(episode), False)
    not_table = scene.robot_zone(camera, episode.state[first], res)
    for o in scene.objects:
        not_table |= grown(scene.masks[o.name]["initial"][2][0], ROBOT_MARGIN_PX * res)
    extent = table_extent(camera, plane, table_mask, not_table)

    records, initial, final = [], {}, {}
    for spec in scene.objects:
        free, fitter, support_plane = scene.fit(spec, False, {k: v[0] for k, v in initial.items()}, free_scale=True)
        distance = float(np.linalg.norm(camera.T_station_cam[:3, 3] - free.matrix(support_plane)[:3, 3]))
        free_residuals = fitter.residuals(free)
        scale = dict(fitted=round(free.scale, 4), residuals=free_residuals.to_dict(),
                     uncertainty=dict(outline=round(free_residuals.half_pixel_scale, 4),
                                      table_height=round(TABLE_HEIGHT_SIGMA_M / distance, 4),
                                      calibration=CALIBRATION_SCALE_SIGMA))
        initial[spec.name] = scene.fit(spec, False, {k: v[0] for k, v in initial.items()}, free_scale=False, start=free)
        final[spec.name] = scene.fit(spec, True, {k: v[0] for k, v in final.items()}, free_scale=False)
        track = scene.track(spec)
        pose, fitter, support_plane = initial[spec.name]
        check = scene.wrist_check(spec, pose, support_plane, fitter.occluder, track["moved_frame"],
                                  out / f"wrist_check_{spec.name}.jpg")
        records.append(dict(
            name=spec.name, run=spec.run, attempt=spec.attempt, glb=relative(spec.glb),
            scale_applied=spec.scale_applied, scale_from=spec.scale_from, scale=scale,
            initial=scene.pose_record(spec, False, *initial[spec.name]),
            final=scene.pose_record(spec, True, *final[spec.name]), wrist_check=check, track=track))
        r = records[-1]
        log(f"{spec.name}: scale {free.scale:.3f} +-{free_residuals.half_pixel_scale:.3f}; initial {r['initial']['position']} "
            f"yaw {r['initial']['yaw_deg']} (IoU {r['initial']['residuals']['iou']}, outline "
            f"{r['initial']['residuals']['outline_mean_px']} px); final {r['final']['position']} yaw {r['final']['yaw_deg']} "
            f"(IoU {r['final']['residuals']['iou']}, outline {r['final']['residuals']['outline_mean_px']} px); moved at frame "
            f"{track['moved_frame']}; wrist " + ", ".join(f"{a} {c.get('offset_px_median')} px" for a, c in check.items()))
    scene.overlay(False, initial, extent, out / "overlay_initial.jpg")
    scene.overlay(True, final, extent, out / "overlay_final.jpg")
    return dict(
        episode=scene.uid,
        calibration=dict(head=relative(scene.calib_dir / "head.json"), wrist=relative(scene.calib_dir / "wrist.json")),
        table=dict(plane=dict(height=round(plane.height, 4), slope=list(plane.slope), normal=plane.normal.round(6).tolist()),
                   evidence=scene.plane_evidence, extent=extent, surroundings=spec_file.get("surroundings")),
        objects=records)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", type=Path, required=True, help="objects.json of the episode's scene")
    args = ap.parse_args()
    episode = Episode(args.episode)
    layout = build(episode, args.objects)
    out = scene_dir(episode.meta["uid"]) / "layout.json"
    out.write_text(json.dumps(layout, indent=1))
    print(out)


if __name__ == "__main__":
    main()
