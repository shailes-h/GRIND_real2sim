"""Refine the wrist calibration with far-field evidence: static objects whose pose the head camera fixed.

`grind.calib.wrist` fits the mount to the gripper's own fingers, 10 cm from the lens.  That pins the camera's
position but leaves its rotation and focal length loose for anything further away.  The scene layout
(`grind.scene.layout`) knows where the objects stand in the station frame from the head camera alone, and the
wrist cameras see them from many arm poses before they are moved.  Here the mount rotation, the focal length
and the image delay are refitted so that the objects' rendered outlines match their masks in the wrist images
while the finger outlines (and the scene matches, where usable) keep matching too.

    python -m grind.calib.wrist_refine episodes/bimanual-yam/000826 --objects scenes/bimanual-yam/000826/objects.json

rewrites runs/calib/<uid>/wrist.json in the same schema and adds, per arm, a `refined` field: the evidence
used, the correction before and the fitted one, residuals before / after on fitted and held-out sightings, and
whether the fitted correction was accepted.  It is rejected, and the finger calibration kept, when the offsets
are not the mount's to explain: see `Refiner.verdict`.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from ..data.episode import Episode
from ..robots.yam import ARMS, YamStation
from ..scene.fit import Pose, fill_holes, render_visible
from ..scene.layout import Scene
from ..scene.spec import ROOT, load_objects, scene_dir
from . import wrist
from .camera import Camera
from .robot_masks import D405_FOCAL
from .silhouette import boundary, distance_to, iou

STEP = np.array([0.01, 0.01, 0.01, 0.001, 0.001, 0.001, 0.02, 0.5])    # rotation, shift, log focal, delay: see wrist.STEP
TRUNCATE_PX = (60.0, 15.0, 15.0)     # outline distances are capped here, one value per descent: wide first, then robust
# A refinement is kept only if it helps the far field without costing the evidence that does not depend on the
# arm's absolute pose (fingers, scene matches); otherwise the offsets are not the mount's and it must not absorb them.
# ... and only if the objects are seen from directions this far apart: from one side, a rotated mount and a
# misplaced object look the same.
MIN_VIEW_SPREAD_DEG = 20.0
MIN_GAIN = 0.2               # share by which the held-out object outline distance must drop
FINGER_SLACK_PX = 1.0        # allowed rise of the held-out finger outline distance
MATCH_SLACK_PX = 0.5         # ... and of the held-out epipolar distance
MIN_PX = 600                 # an object must cover this much of the wrist image, in the mask and in the prediction
MARGIN_PX = 6                # outline pixels this close to the image border or to the fingers are not compared
UNTOUCHED_PX = 1.5           # head-view outline shift below which an object has certainly not been touched
MAX_SIGHTINGS = 45           # per camera; more only slow the fit down
MIN_SIGHTINGS = 6            # fitted ones, below which a camera is left alone


@dataclass
class Sighting:
    """A static object in one wrist frame."""
    name: str
    frame: int
    mask: np.ndarray
    triangles: np.ndarray            # station frame
    occluder: np.ndarray | None      # the object it rests in, if any
    compare: np.ndarray              # pixels where outlines are compared (away from fingers and image border)
    held_out: bool = False


def correction_vector(correction: dict, width: int = 640) -> np.ndarray:
    """The parameter vector of `grind.calib.wrist` (relative to the station model) for a stored `correction`."""
    c = correction
    return np.concatenate([np.radians(c["rotation_deg"]), np.array(c["shift_mm"]) / 1000,
                           [np.log(c["focal_px"] / (D405_FOCAL * width / 640)), c["image_delay_frames"]]])


def correction_record(p: np.ndarray, width: int = 640) -> dict:
    return dict(rotation_deg=np.degrees(p[:3]).round(3).tolist(), shift_mm=(p[3:6] * 1000).round(2).tolist(),
                focal_px=round(float(D405_FOCAL * width / 640 * np.exp(p[6])), 2), image_delay_frames=round(float(p[7]), 2))


def camera_at(station: YamStation, states: np.ndarray, arm: str, p: np.ndarray, frame: float, shape: tuple[int, int]) -> Camera:
    """The wrist camera with correction `p` as it was when the image of `frame` was taken (p[7] frames earlier)."""
    t = float(np.clip(frame - p[7], 0, len(states) - 1))
    lo = int(t)
    hi = min(lo + 1, len(states) - 1)
    state = states[lo] + (t - lo) * (states[hi] - states[lo])
    model = wrist.camera_in_model_frame(p, shape)
    return model.moved(station.link_poses(state)[f"{arm}_camera"][0] @ model.T_station_cam)


def untouched_until(track: dict) -> int:
    """Last segmented frame before the head camera sees the object's outline shift at all."""
    for f, shift in zip(track["frame"], track["shift_px"]):
        if shift is None or shift > UNTOUCHED_PX:
            return f - 1
    return track["frame"][-1]


def sightings(scene: Scene, layout: dict, arm: str, p: np.ndarray, until=untouched_until) -> list[Sighting]:
    """Every slow wrist frame of `arm` that shows a not yet touched object clear of the fingers and the border.

    `until` gives, for an object's track in the layout, the last frame it counts as untouched.
    """
    slow = set(wrist.slow_frames(scene.episode).tolist())
    placed, out = {}, []
    for record in layout["objects"]:
        name, initial = record["name"], record["initial"]
        plane = scene.plane.raised(initial["position"][2] - scene.plane.z(initial["position"][:2]))
        pose = Pose(initial["position"][0], initial["position"][1], np.radians(initial["yaw_deg"]))
        placed[name] = pose.place(scene.triangles[name], plane)
        occluder = placed.get(initial["support"])
        last = until(record["track"])
        frames, scores, masks = scene.masks[name][f"{arm}_image"]
        for f, score, mask in zip(frames.tolist(), scores.tolist(), masks):
            if score == 0 or f not in slow or f > last or mask.sum() < MIN_PX:
                continue
            if occluder is None:
                mask = fill_holes(mask)          # what lies in the object is cut out of its mask, not out of its outline
            camera = camera_at(scene.station, scene.episode.state, arm, p, f, mask.shape)
            expected = render_visible(camera, placed[name], occluder)
            blocked = scene.robot_zone(camera, scene.episode.state[f])
            blocked[[0, -1], :] = blocked[:, [0, -1]] = True
            k = 2 * MARGIN_PX + 1
            compare = ~cv2.dilate(blocked.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))).astype(bool)
            seen = [(boundary(m) & compare).sum() / max(boundary(m).sum(), 1) for m in (mask, expected)]
            if expected.sum() >= MIN_PX and min(seen) > 0.6:
                out.append(Sighting(name, f, mask, placed[name], occluder, compare))
    out = out[::max(1, -(-len(out) // MAX_SIGHTINGS))]
    for i, s in enumerate(out):
        s.held_out = i % 3 == 2
    return out


def outline_px(s: Sighting, camera: Camera, truncate: float = np.inf) -> float:
    """Mean symmetric distance between the rendered and the segmented outline of one sighting."""
    edge_model = boundary(render_visible(camera, s.triangles, s.occluder)) & s.compare
    edge_mask = boundary(s.mask) & s.compare
    if not edge_model.any() or not edge_mask.any():
        return min(truncate, float(np.hypot(*s.mask.shape)))
    return 0.5 * float(np.minimum(distance_to(edge_mask)[edge_model], truncate).mean()
                       + np.minimum(distance_to(edge_model)[edge_mask], truncate).mean())


def centroid_offset_px(s: Sighting, camera: Camera) -> np.ndarray:
    """(dx, dy): where the mask's centre of area lies relative to the rendered one."""
    rendered = render_visible(camera, s.triangles, s.occluder)
    if not rendered.any():
        return np.full(2, np.nan)
    return np.argwhere(s.mask).mean(0)[::-1] - np.argwhere(rendered).mean(0)[::-1]


class Refiner:
    """One wrist camera: its finger evidence (`wrist.Evidence`), its sightings and the correction to start from."""

    def __init__(self, station: YamStation, episode: Episode, fingers: wrist.Evidence, found: list[Sighting], start: np.ndarray):
        self.station, self.episode, self.arm = station, episode, fingers.arm
        self.fingers, self.sightings, self.start = fingers, found, np.asarray(start, float)
        self.use_matches = wrist.scene_is_usable(fingers, station)

    def camera(self, p: np.ndarray, s: Sighting) -> Camera:
        return camera_at(self.station, self.fingers.states, self.arm, p, s.frame, s.mask.shape)

    def view_spread_deg(self) -> float:
        """Largest angle between the directions any one object is seen from."""
        spread = 0.0
        for name in {s.name for s in self.sightings}:
            rows = [s for s in self.sightings if s.name == name]
            rays = np.array([s.triangles.mean((0, 1)) - self.camera(self.start, s).T_station_cam[:3, 3] for s in rows])
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            spread = max(spread, float(np.degrees(np.arccos(np.clip(rays @ rays.T, -1, 1))).max()))
        return spread

    def loss(self, p: np.ndarray, truncate: float) -> float:
        finger_frames, matches = self.fingers.split(held_out=False)
        total = np.mean([outline_px(s, self.camera(p, s), truncate) for s in self.sightings if not s.held_out])
        total += np.minimum(wrist.finger_outline_px(self.fingers, p, finger_frames, wrist.FINGER_TRUNCATE_PX),
                            wrist.FINGER_TRUNCATE_PX).mean()
        if self.use_matches:
            total += np.minimum(wrist.epipolar_px(self.fingers, self.station, p, matches), wrist.MATCH_TRUNCATE_PX).mean()
        return float(total + ((p[3:6] / wrist.MOUNT_SIGMA_M) ** 2).sum() * 0.1 + (p[7] / 3.0) ** 2 * 0.1)

    def solve(self, log=print) -> np.ndarray:
        p = self.start.copy()
        for round_, truncate in enumerate(TRUNCATE_PX):
            simplex = np.vstack([p, p + np.diag(STEP / 2 ** round_)])
            r = minimize(self.loss, p, args=(truncate,), method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-4, maxfev=1200))
            p = r.x
            log(f"{self.arm} polish {round_}: loss {r.fun:.3f}, {r.nfev} evaluations")
        return p

    def residuals(self, p: np.ndarray) -> dict:
        out = {}
        for name, held_out in (("fit", False), ("held_out", True)):
            rows = [s for s in self.sightings if s.held_out == held_out]
            finger_frames, matches = self.fingers.split(held_out)
            row = dict(sightings=len(rows))
            if rows:
                cams = [self.camera(p, s) for s in rows]
                offsets = np.array([centroid_offset_px(s, c) for s, c in zip(rows, cams)])
                row.update(
                    object_outline_px_median=round(float(np.median([outline_px(s, c) for s, c in zip(rows, cams)])), 2),
                    object_centroid_px_median=round(float(np.nanmedian(np.hypot(*offsets.T))), 2),
                    object_centroid_px_mean_dx_dy=np.nanmean(offsets, axis=0).round(1).tolist(),
                    object_iou_median=round(float(np.median(
                        [iou(render_visible(c, s.triangles, s.occluder), s.mask) for s, c in zip(rows, cams)])), 3),
                    per_object={n: round(float(np.median([outline_px(s, c) for s, c in zip(rows, cams) if s.name == n])), 2)
                                for n in sorted({s.name for s in rows})})
            row["finger_outline_px_median"] = round(float(np.median(wrist.finger_outline_px(self.fingers, p, finger_frames))), 2)
            if len(matches):
                row["epipolar_px_median"] = round(float(np.median(wrist.epipolar_px(self.fingers, self.station, p, matches))), 2)
            out[name] = row
        return out

    def verdict(self, before: dict, after: dict) -> tuple[bool, str]:
        """Whether the refined correction is a better mount, judged on held-out evidence only."""
        b, a = before["held_out"], after["held_out"]
        if self.view_spread_deg() < MIN_VIEW_SPREAD_DEG:
            return False, "the objects are seen from one side only: a mount error cannot be told from a misplaced object"
        if a["object_outline_px_median"] > (1 - MIN_GAIN) * b["object_outline_px_median"]:
            return False, "a constant mount correction does not explain the object offsets"
        if a["finger_outline_px_median"] > b["finger_outline_px_median"] + FINGER_SLACK_PX:
            return False, "the correction the objects ask for moves the fingers off their masks"
        if "epipolar_px_median" in a and self.use_matches and a["epipolar_px_median"] > b["epipolar_px_median"] + MATCH_SLACK_PX:
            return False, "the correction the objects ask for breaks the scene matches between wrist frames"
        return True, "objects, fingers and scene matches agree on the refined mount"

    def overlay(self, before: np.ndarray, after: np.ndarray, path: Path, n: int = 8) -> None:
        """Object outlines on wrist frames: mask (magenta), before (red), refined (green)."""
        rows = self.sightings[::max(1, len(self.sightings) // n)][:n]
        if not rows:
            return
        tiles = []
        for s, image in zip(rows, self.episode.frames(f"{self.arm}_image", [s.frame for s in rows])):
            image = image.copy()
            image[boundary(s.mask)] = (255, 0, 255)
            image[boundary(render_visible(self.camera(before, s), s.triangles, s.occluder))] = (255, 0, 0)
            image[boundary(render_visible(self.camera(after, s), s.triangles, s.occluder))] = (0, 255, 0)
            cv2.putText(image, f"{s.name} {s.frame}{' held out' if s.held_out else ''}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (255, 255, 0), 2)
            tiles.append(image)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def updated(record: dict, station: YamStation, arm: str, p: np.ndarray) -> dict:
    """An arm's wrist record with correction `p` in place of the stored one (same schema)."""
    k = record["intrinsics"]
    cam = wrist.camera_in_model_frame(p, (k["height"], k["width"]))
    rest = station.link_poses(np.zeros(14))
    flange_T_model = np.linalg.inv(rest[f"{arm}_gripper"][0]) @ rest[f"{arm}_camera"][0]
    return record | dict(intrinsics=k | dict(fx=cam.fx, fy=cam.fy), T_gripper_cam=(flange_T_model @ wrist.mount(p)).tolist(),
                         correction=correction_record(p, k["width"]))


def refine(episode: Episode, objects_file: Path, log=print) -> dict:
    scene = Scene(episode, load_objects(objects_file))
    layout_file = scene_dir(scene.uid) / "layout.json"
    layout = json.loads(layout_file.read_text())
    calib_file = scene.calib_dir / "wrist.json"
    record = json.loads(calib_file.read_text())
    for arm in ARMS:
        # always start from the finger calibration, also when the file has been refined before
        start = correction_vector(record[arm].get("refined", {}).get("correction_before", record[arm]["correction"]))
        refiner = Refiner(scene.station, episode, wrist.gather(episode, scene.station, arm),
                          sightings(scene, layout, arm, start), start)
        log(f"{arm}: {len(refiner.sightings)} sightings of {sorted({s.name for s in refiner.sightings})}, "
            f"scene matches {'used' if refiner.use_matches else 'not used'}")
        if len([s for s in refiner.sightings if not s.held_out]) < MIN_SIGHTINGS:
            log(f"{arm}: too few sightings, left as it is")
            continue
        p = refiner.solve(log)
        before, after = refiner.residuals(start), refiner.residuals(p)
        accepted, reason = refiner.verdict(before, after)
        record[arm] = updated(record[arm], scene.station, arm, p if accepted else start)
        record[arm]["refined"] = dict(
            accepted=accepted, reason=reason,
            evidence=dict(layout=str(layout_file.relative_to(ROOT)), objects=sorted({s.name for s in refiner.sightings}),
                          frames=sorted({s.frame for s in refiner.sightings}),
                          view_spread_deg=round(refiner.view_spread_deg(), 1), scene_matches_used=refiner.use_matches),
            correction_before=correction_record(start), correction_fitted=correction_record(p), before=before, after=after)
        refiner.overlay(start, p, scene.calib_dir / f"wrist_refine_{arm}.jpg")
        log(f"{arm}: {'accepted' if accepted else 'REJECTED'}: {reason}\n{arm}: fitted {correction_record(p)}\n"
            f"{arm}: before {json.dumps(before['held_out'])}\n{arm}: after  {json.dumps(after['held_out'])}")
    calib_file.write_text(json.dumps(record, indent=1))
    return record


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", type=Path, required=True, help="objects.json of the episode's scene")
    args = ap.parse_args()
    refine(Episode(args.episode), args.objects)


if __name__ == "__main__":
    main()
