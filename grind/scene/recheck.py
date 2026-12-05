"""Second opinion on one object of a layout: its pose, size and height against the head and a wrist camera together.

The head camera looks down on the table.  It fixes where an object's outline lies, but a taller object with a
smaller footprint draws nearly the same outline from above.  A wrist camera sees the object from the side and
tells the two apart, yet its own pose carries the arm's errors.  So every wrist frame is first turned until
an `anchor` object (one whose layout pose is trusted, close to the object in the image) lies on its mask;
after that only the object relative to the anchor is compared, which a wrong camera pose hardly changes.

    python -m grind.scene.recheck episodes/bimanual-yam/000826 --objects scenes/bimanual-yam/000826/objects.json \
        --object pot --anchor ball --arm left

writes runs/scenes/<uid>/layout_proposal_<object>.json: for each model (pose; pose and scale; pose and height;
all) what was fitted and the residuals in both cameras on fitted and held-out wrist frames, and the model
proposed, with an overlay of the held-out wrist frames beside it.  layout.json is not touched.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import minimize

from ..calib import wrist_refine
from ..calib.camera import Camera
from ..calib.silhouette import boundary, distance_to
from ..data.episode import Episode
from .fit import Plane, Pose, PoseFitter, fill_holes, render_visible, surface_height
from .layout import Scene, relative
from .spec import load_objects, scene_dir

MODELS = {"pose": (1, 1, 1, 0, 0), "pose+scale": (1, 1, 1, 1, 0), "pose+height": (1, 1, 1, 0, 1), "pose+scale+height": (1, 1, 1, 1, 1)}
STEP = np.array([0.003, 0.003, 0.03, 0.02, 0.05])      # x, y (m), yaw (rad), log scale, log height: initial simplex
TRUNCATE_PX = (30.0, 10.0, 10.0)                       # wrist outline distances are capped here, one value per descent
HEAD_WEIGHT = 3.0                                      # a head pixel spans about three wrist pixels on the table
MIN_GAIN = 0.2                                         # a proposal must cut the held-out wrist outline distance by this share


@dataclass
class WristView:
    camera: Camera                 # as calibrated
    mask: np.ndarray               # the object
    compare: np.ndarray            # pixels where its outline is compared
    anchor_mask: np.ndarray
    held_out: bool


def turned(camera: Camera, shift_px: np.ndarray) -> Camera:
    """`camera` rotated about its centre so that what it sees moves by (dx, dy) pixels at the image centre."""
    R = cv2.Rodrigues(np.array([-shift_px[1] / camera.fy, shift_px[0] / camera.fx, 0.0]))[0]
    T = camera.T_station_cam.copy()
    T[:3, :3] = T[:3, :3] @ R.T
    return camera.moved(T)


class Recheck:
    """One object lying on `plane` with an anchor object resting in or beside it; q = (dx, dy, dyaw, log scale, log height)."""

    def __init__(self, camera: Camera, mask: np.ndarray, ignore: np.ndarray | None, plane: Plane, triangles: np.ndarray,
                 pose: Pose, anchor_triangles: np.ndarray, anchor_pose: Pose, anchor_rests_on_it: bool, views: list[WristView]):
        self.camera, self.mask, self.ignore, self.plane = camera, mask, ignore, plane
        self.triangles, self.pose, self.views = triangles, pose, views
        self.anchor_triangles, self.anchor_pose, self.anchor_rests_on_it = anchor_triangles, anchor_pose, anchor_rests_on_it

    def model(self, q: np.ndarray) -> tuple[np.ndarray, Pose]:
        """The object's triangles in its own frame, resized, and its pose."""
        size = np.exp(q[3]) * np.array([1.0, 1.0, np.exp(q[4])])
        return self.triangles * size, replace(self.pose, x=self.pose.x + q[0], y=self.pose.y + q[1], yaw=self.pose.yaw + q[2])

    def placed(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Station-frame triangles of the object and of the anchor (which rides on the object if it rests on it)."""
        triangles, pose = self.model(q)
        obj = pose.place(triangles, self.plane)
        plane, xy = self.plane, [self.anchor_pose.x, self.anchor_pose.y]
        if self.anchor_rests_on_it:
            plane = plane.raised(surface_height(obj, xy) - plane.z(xy))
        return obj, self.anchor_pose.place(self.anchor_triangles, plane)

    def head_px(self, q: np.ndarray) -> float:
        """Mean outline distance in the head view, as the layout measures it (camera pixels)."""
        triangles, pose = self.model(q)
        return PoseFitter(self.camera, triangles, self.mask, self.plane, self.ignore).residuals(pose).outline_mean_px

    def wrist_px(self, q: np.ndarray, held_out: bool, truncate: float = np.inf, anchored: bool = True) -> np.ndarray:
        """Per wrist view, the mean symmetric outline distance of the object once the anchor lies on its mask."""
        obj, anchor = self.placed(q)
        out = []
        for v in self.views:
            if v.held_out != held_out:
                continue
            camera = v.camera
            for _ in range(2 if anchored else 0):
                drawn = render_visible(camera, anchor, obj)
                if not drawn.any():
                    break
                camera = turned(camera, np.argwhere(v.anchor_mask).mean(0)[::-1] - np.argwhere(drawn).mean(0)[::-1])
            edge_model, edge_mask = boundary(render_visible(camera, obj)) & v.compare, boundary(v.mask) & v.compare
            out.append(truncate if not edge_model.any() else
                       0.5 * (np.minimum(distance_to(edge_mask)[edge_model], truncate).mean()
                              + np.minimum(distance_to(edge_model)[edge_mask], truncate).mean()))
        return np.array(out)

    def solve(self, kind: str) -> np.ndarray:
        free = np.array(MODELS[kind], bool)

        def full(x):
            q = np.zeros(5)
            q[free] = x
            return q

        x = np.zeros(free.sum())
        for round_, truncate in enumerate(TRUNCATE_PX):
            simplex = np.vstack([x, x + np.diag(STEP[free] / 2 ** round_)])
            x = minimize(lambda x: HEAD_WEIGHT * self.head_px(full(x)) + self.wrist_px(full(x), False, truncate).mean(), x,
                         method="Nelder-Mead", options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-3, maxfev=400)).x
        return full(x)

    def residuals(self, q: np.ndarray) -> dict:
        return dict(head_outline_px_mean=round(float(self.head_px(q)), 2),
                    wrist_fit_px_median=round(float(np.median(self.wrist_px(q, False))), 2),
                    wrist_held_out_px_median=round(float(np.median(self.wrist_px(q, True))), 2),
                    wrist_held_out_px_median_unanchored=round(float(np.median(self.wrist_px(q, True, anchored=False))), 2))

    def change(self, q: np.ndarray) -> dict:
        """`q` as a change to the layout: where the object goes and by how much its model is resized."""
        _, pose = self.model(q)
        T = pose.matrix(self.plane)
        return dict(position=T[:3, 3].round(5).tolist(), yaw_deg=round(float(np.degrees(pose.yaw)), 2),
                    moved_mm=(q[:2] * 1000).round(1).tolist(), turned_deg=round(float(np.degrees(q[2])), 2),
                    scale_xy=round(float(np.exp(q[3])), 4), scale_z=round(float(np.exp(q[3] + q[4])), 4),
                    height_m=round(float(self.triangles[..., 2].max() * np.exp(q[3] + q[4])), 4))

    def overlay(self, before: np.ndarray, after: np.ndarray, images: list[np.ndarray], path: Path) -> None:
        """Held-out wrist frames, anchored: mask (magenta), layout (red), proposal (green)."""
        tiles = []
        for v, image in zip([v for v in self.views if v.held_out], images):
            image = image.copy()
            image[boundary(v.mask)] = (255, 0, 255)
            for q, colour in ((before, (255, 0, 0)), (after, (0, 255, 0))):
                obj, anchor = self.placed(q)
                camera = v.camera
                for _ in range(2):
                    drawn = render_visible(camera, anchor, obj)
                    camera = turned(camera, np.argwhere(v.anchor_mask).mean(0)[::-1] - np.argwhere(drawn).mean(0)[::-1])
                image[boundary(render_visible(camera, obj))] = colour
            tiles.append(image)
        tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % 4)
        sheet = np.concatenate([np.concatenate(tiles[i:i + 4], 1) for i in range(0, len(tiles), 4)], 0)
        cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def proposed(before: dict, after: dict[str, dict]) -> tuple[str | None, str]:
    """The model to propose: the one that fits both views best, if the wrist view gains enough from it."""
    def both(r):
        return HEAD_WEIGHT * r["head_outline_px_mean"] + r["wrist_held_out_px_median"]

    kind = min(after, key=lambda k: both(after[k]))
    if both(after[kind]) >= both(before):
        return None, "every change that helps in the wrist view costs more in the head view"
    if after[kind]["wrist_held_out_px_median"] > (1 - MIN_GAIN) * before["wrist_held_out_px_median"]:
        return None, "no change of pose or size brings the object much closer to its masks in the wrist view"
    return kind, "it fits the head view and the held-out wrist frames best, taken together"


def recheck(episode: Episode, objects_file: Path, name: str, anchor: str, arm: str, log=print) -> dict:
    scene = Scene(episode, load_objects(objects_file))
    out_dir = scene_dir(scene.uid)
    layout = json.loads((out_dir / "layout.json").read_text())
    records = {o["name"]: o["initial"] for o in layout["objects"]}
    poses = {n: Pose(r["position"][0], r["position"][1], np.radians(r["yaw_deg"])) for n, r in records.items()}
    if records[name]["support"] != "table":
        raise ValueError(f"{name} does not stand on the table")
    seen: dict[int, dict] = {}
    for s in wrist_refine.sightings(scene, layout, arm, wrist_refine.correction_vector(scene.wrist[arm]["correction"])):
        seen.setdefault(s.frame, {})[s.name] = s
    frames = [f for f in sorted(seen) if {name, anchor} <= set(seen[f])]
    start = wrist_refine.correction_vector(scene.wrist[arm]["correction"])
    views = [WristView(wrist_refine.camera_at(scene.station, episode.state, arm, start, f, seen[f][name].mask.shape),
                       seen[f][name].mask, seen[f][name].compare, seen[f][anchor].mask, held_out=i % 3 == 2)
             for i, f in enumerate(frames)]
    head_frames, _, (mask,) = scene.masks[name]["initial"]
    zone = scene.robot_zone(scene.camera, episode.state[head_frames], mask.shape[1] / scene.camera.width)
    check = Recheck(scene.camera, fill_holes(mask), zone, scene.plane, scene.triangles[name], poses[name],
                    scene.triangles[anchor], poses[anchor], records[anchor]["support"] == name, views)
    before = check.residuals(np.zeros(5))
    log(f"{name} against {anchor} in {len(views)} {arm} wrist frames; layout: {json.dumps(before)}")
    fitted = {kind: check.solve(kind) for kind in MODELS}
    after = {kind: check.residuals(q) for kind, q in fitted.items()}
    for kind in MODELS:
        log(f"{kind}: {json.dumps(check.change(fitted[kind]))}\n{kind}: {json.dumps(after[kind])}")
    kind, reason = proposed(before, after)
    log(f"proposed: {kind}: {reason}")
    out = dict(object=name, anchor=anchor, arm=arm, layout=relative(out_dir / "layout.json"), wrist_frames=frames,
               held_out_frames=[f for f, v in zip(frames, views) if v.held_out], before=before,
               models={k: dict(change=check.change(fitted[k]), after=after[k]) for k in MODELS},
               proposed=kind, reason=reason, change=check.change(fitted[kind]) if kind else None)
    if kind:
        held = [f for f, v in zip(frames, views) if v.held_out]
        check.overlay(np.zeros(5), fitted[kind], episode.frames(f"{arm}_image", held), out_dir / f"layout_proposal_{name}.jpg")
    (out_dir / f"layout_proposal_{name}.json").write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", type=Path, required=True, help="objects.json of the episode's scene")
    ap.add_argument("--object", required=True, help="the object to check; it must stand on the table")
    ap.add_argument("--anchor", required=True, help="a trusted object seen with it in the wrist frames")
    ap.add_argument("--arm", required=True, choices=("left", "right"))
    args = ap.parse_args()
    recheck(Episode(args.episode), args.objects, args.object, args.anchor, args.arm)


if __name__ == "__main__":
    main()
