"""Is the arm where its joint readings say?  Joint zero offsets and sag under gravity, fitted with the wrist mount.

The wrist cameras see static objects 10-30 px away from where forward kinematics and the calibrated mount put
them, and for some cameras the offset changes with the arm's pose, which no mount can do.  Two arm errors could:

  offsets   the zero of a joint is off by a constant angle;
  sag       a joint yields to the gravity torque of what it carries: angle = reading + coefficient * torque.

Per arm, each model is fitted together with the wrist mount (`grind.calib.wrist`'s eight parameters) against
everything that sees the arm: the head camera's robot outlines, the wrist camera's sightings of static objects
(`grind.calib.wrist_refine`), its finger outlines and, where usable, the scene matches between wrist frames.
The head and the fingers split the blame: the head sees the arm but not the mount, the fingers see the mount
but not the arm.

    python -m grind.calib.arm episodes/bimanual-yam/000826 --objects scenes/bimanual-yam/000826/objects.json

writes runs/calib/<uid>/arm.json: per arm the accepted correction (zeros when none is), and for every model
what was fitted and the residuals on fitted and held-out evidence.  `corrected` applies a record to joint states.
A model is accepted only if, on held-out evidence, it explains the objects better than a refitted mount alone
without costing the head outlines, the fingers or the scene matches (`ArmFitter.verdict`); it then comes with
the wrist correction it was fitted with (`wrist_correction`), which belongs to it.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from ..data.episode import Episode
from ..robots.yam import ARMS, YamStation
from ..scene.layout import Scene
from ..scene.spec import ROOT, load_objects, scene_dir
from . import head, wrist, wrist_refine
from .camera import Camera
from .silhouette import RobotModel, boundary, distance_to, iou, render

G = 9.81                            # m/s2, along -z of the station frame
OFFSET_JOINTS = (0, 1, 2, 3, 4)     # joints whose zero is fitted: all but the roll of the tool, which no evidence resolves
SAG_JOINTS = (1, 2, 3)              # the three parallel joints that carry the arm against gravity
MODELS = {"mount": (False, False), "offsets": (True, False), "sag": (False, True), "offsets+sag": (True, True)}
STEP_OFFSET = 0.01                  # rad, initial simplex
STEP_SAG = 0.002                    # rad/Nm
OFFSET_SIGMA = np.radians(3.0)      # weak prior: the arms were zeroed with care
HEAD_WEIGHT = 2.0                   # one arm is half of what the head outline shows
HEAD_SLACK_PX = 0.1                 # allowed rise of the held-out head outline distance


class Gravity:
    """Gravity torque about each arm joint, from the link masses of the station model."""

    def __init__(self, station: YamStation):
        self.station = station
        urdf = station.urdf
        children: dict[str, list[str]] = {}
        for j in urdf.joints.values():
            children.setdefault(j.parent, []).append(j.child)

        def carried(link: str) -> list[str]:
            return [link] + [l for c in children.get(link, []) for l in carried(c)]

        self.joints = [[urdf.joints[f"{arm}_joint{i + 1}"] for i in range(6)] for arm in ARMS]
        self.carried = {j.name: [l for l in carried(j.child) if l in urdf.inertials] for joints in self.joints for j in joints}

    def torques(self, states: np.ndarray) -> np.ndarray:
        """(T, 14) states -> (T, 14) Nm about the joint axes, positive where gravity pushes the reading up (grippers: 0)."""
        states = np.atleast_2d(np.asarray(states, float))
        poses = self.station.link_poses(states)
        out = np.zeros_like(states)
        for a, joints in enumerate(self.joints):
            for i, j in enumerate(joints):
                T = poses[j.child]
                moment = np.zeros((len(states), 3))
                for link in self.carried[j.name]:
                    mass, com = self.station.urdf.inertials[link]
                    arm = poses[link][:, :3, :3] @ com + poses[link][:, :3, 3] - T[:, :3, 3]
                    moment += np.cross(arm, [0.0, 0.0, -mass * G])
                out[:, 7 * a + i] = ((T[:, :3, :3] @ j.axis) * moment).sum(1)
        return out


def corrected(station: YamStation, states: np.ndarray, record: dict) -> np.ndarray:
    """Recorded joint states (T, 14) -> the states the arms were in, by an arm.json record (see `load`)."""
    states = np.array(np.atleast_2d(states), float)
    torque = Gravity(station).torques(states)
    for a, arm in enumerate(ARMS):
        joints = slice(7 * a, 7 * a + 6)
        offsets, sag = np.radians(record[arm]["joint_offset_deg"]), np.radians(record[arm]["sag_deg_per_nm"])
        states[:, joints] += offsets + sag * torque[:, joints]
    return states


def load(path: Path | str) -> dict:
    """An arm.json file -> arm -> {joint_offset_deg, sag_deg_per_nm}, six values each, for `corrected`."""
    record = json.loads(Path(path).read_text())
    return {arm: {k: record[arm][k] for k in ("joint_offset_deg", "sag_deg_per_nm")} for arm in ARMS}


class ArmFitter:
    """One arm and one model: parameters are the wrist correction (8), then joint offsets, then sag coefficients."""

    def __init__(self, station: YamStation, camera: Camera, views: list[head.View], refiner: wrist_refine.Refiner, kind: str):
        self.station, self.camera, self.views, self.refiner, self.kind = station, camera, views, refiner, kind
        self.arm, self.recorded, self.view_spread_deg = refiner.arm, refiner.fingers, refiner.view_spread_deg()
        self.joints = slice(7 * ARMS.index(self.arm), 7 * ARMS.index(self.arm) + 6)
        self.torque = Gravity(station).torques(self.recorded.states)[:, self.joints]
        self.model = RobotModel(station, cell=0.002)
        self.edges = [boundary(v.mask) for v in views]
        self.edge_dist = [distance_to(e) for e in self.edges]
        with_offsets, with_sag = MODELS[kind]
        self.n_offsets = len(OFFSET_JOINTS) * with_offsets
        self.start = np.concatenate([refiner.start, np.zeros(self.n_offsets + len(SAG_JOINTS) * with_sag)])
        self.step = np.concatenate([wrist_refine.STEP, np.full(self.n_offsets, STEP_OFFSET),
                                    np.full(len(self.start) - 8 - self.n_offsets, STEP_SAG)])

    def arm_correction(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Joint offsets (rad) and sag coefficients (rad/Nm, never negative: a joint yields to its load), six each."""
        offsets, sag = np.zeros(6), np.zeros(6)
        if self.n_offsets:
            offsets[list(OFFSET_JOINTS)] = x[8:8 + self.n_offsets]
        if len(x) > 8 + self.n_offsets:
            sag[list(SAG_JOINTS)] = np.abs(x[8 + self.n_offsets:])
        return offsets, sag

    def states(self, x: np.ndarray) -> np.ndarray:
        offsets, sag = self.arm_correction(x)
        out = self.recorded.states.copy()
        out[:, self.joints] += offsets + sag * self.torque
        return out

    def head_px(self, states: np.ndarray, held_out: bool, truncate: float = np.inf) -> tuple[np.ndarray, np.ndarray]:
        """Per head view: mean symmetric outline distance of the robot model to the mask, and their IoU."""
        px, overlap = [], []
        for v, edge, dist in zip(self.views, self.edges, self.edge_dist):
            if v.held_out != held_out:
                continue
            drawn = render(self.camera, self.model.triangles(states[v.frame]))
            e = boundary(drawn)
            overlap.append(iou(drawn, v.mask))
            px.append(truncate if not e.any() else
                      0.5 * (np.minimum(dist[e], truncate).mean() + np.minimum(distance_to(e)[edge], truncate).mean()))
        return np.array(px), np.array(overlap)

    def loss(self, x: np.ndarray, truncate: float) -> float:
        states = self.states(x)
        self.refiner.fingers = replace(self.recorded, states=states)
        offsets, _ = self.arm_correction(x)
        return float(self.refiner.loss(x[:8], truncate) + HEAD_WEIGHT * self.head_px(states, False, head.TRUNCATE_PX)[0].mean()
                     + ((offsets / OFFSET_SIGMA) ** 2).sum() * 0.1)

    def solve(self, log=print) -> np.ndarray:
        x = self.start.copy()
        for round_, truncate in enumerate(wrist_refine.TRUNCATE_PX):
            simplex = np.vstack([x, x + np.diag(self.step / 2 ** round_)])
            r = minimize(self.loss, x, args=(truncate,), method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-4, maxfev=100 * len(x)))
            x = r.x
            log(f"{self.arm} {self.kind} polish {round_}: loss {r.fun:.3f}, {r.nfev} evaluations")
        return x

    def residuals(self, x: np.ndarray) -> dict:
        """`Refiner.residuals` of the wrist camera on the corrected arm, plus the head camera's view of the robot."""
        states = self.states(x)
        self.refiner.fingers = replace(self.recorded, states=states)
        out = self.refiner.residuals(x[:8])
        for name, held_out in (("fit", False), ("held_out", True)):
            px, overlap = self.head_px(states, held_out)
            out[name] |= dict(head_views=len(px), head_outline_px_mean=round(float(px.mean()), 2),
                              head_iou_median=round(float(np.median(overlap)), 4))
        return out

    def record(self, x: np.ndarray) -> dict:
        offsets, sag = self.arm_correction(x)
        return dict(joint_offset_deg=np.degrees(offsets).round(3).tolist(), sag_deg_per_nm=np.degrees(sag).round(4).tolist(),
                    wrist_correction=wrist_refine.correction_record(x[:8]))

    def verdict(self, before: dict, mount: dict, after: dict) -> tuple[bool, str]:
        """Whether this arm model is kept, on held-out evidence: against no correction and a refitted mount alone."""
        b, m, a = before["held_out"], mount["held_out"], after["held_out"]
        if self.view_spread_deg < wrist_refine.MIN_VIEW_SPREAD_DEG:
            return False, "the objects are seen from one side only: an arm error cannot be told from a misplaced object"
        if a["head_outline_px_mean"] > b["head_outline_px_mean"] + HEAD_SLACK_PX:
            return False, "the head camera sees the corrected arm further from its outline"
        reference = min(b["object_outline_px_median"], m["object_outline_px_median"])
        if a["object_outline_px_median"] >= (1 - wrist_refine.MIN_GAIN) * reference:
            return False, "it explains the object offsets no better than the recorded arm with a refitted mount"
        if a["finger_outline_px_median"] > b["finger_outline_px_median"] + wrist_refine.FINGER_SLACK_PX:
            return False, "it moves the fingers off their masks"
        matches = self.refiner.use_matches and "epipolar_px_median" in a
        if matches and a["epipolar_px_median"] > b["epipolar_px_median"] + wrist_refine.MATCH_SLACK_PX:
            return False, "it breaks the scene matches between wrist frames"
        return True, "head outlines, objects, fingers and scene matches agree on the corrected arm"


_FITTERS: dict[tuple[str, str], ArmFitter] = {}      # set before the pool forks


def _solve(key: tuple[str, str]) -> np.ndarray:
    return _FITTERS[key].solve()


def still_until(track: dict) -> int:
    """Last frame the layout counts the object as standing where it was first seen."""
    return track["still_until"] if track["still_until"] is not None else track["frame"][-1]


def fit(episode: Episode, objects_file: Path, log=print) -> dict:
    scene = Scene(episode, load_objects(objects_file))
    layout_file = scene_dir(scene.uid) / "layout.json"
    layout = json.loads(layout_file.read_text())
    out_file = scene.calib_dir / "arm.json"
    views = head.select_views(episode, scene.station, 36)
    for arm in ARMS:
        start = wrist_refine.correction_vector(scene.wrist[arm]["correction"])
        refiner = wrist_refine.Refiner(scene.station, episode, wrist.gather(episode, scene.station, arm),
                                       wrist_refine.sightings(scene, layout, arm, start, still_until), start)
        log(f"{arm}: {len(refiner.sightings)} sightings of {sorted({s.name for s in refiner.sightings})}, "
            f"seen from {refiner.view_spread_deg():.1f} deg apart")
        for kind in MODELS:
            _FITTERS[arm, kind] = ArmFitter(scene.station, scene.camera, views, refiner, kind)
    with multiprocessing.get_context("fork").Pool(len(_FITTERS)) as pool:
        solved = dict(zip(_FITTERS, pool.map(_solve, list(_FITTERS), chunksize=1)))
    out = {}
    for arm in ARMS:
        refiner = _FITTERS[arm, "mount"].refiner
        before = _FITTERS[arm, "mount"].residuals(_FITTERS[arm, "mount"].start)
        after = {kind: _FITTERS[arm, kind].residuals(solved[arm, kind]) for kind in MODELS}
        out[arm] = dict(accepted=None, joint_offset_deg=[0.0] * 6, sag_deg_per_nm=[0.0] * 6,
                        evidence=dict(layout=str(layout_file.relative_to(ROOT)), objects=sorted({s.name for s in refiner.sightings}),
                                      frames=sorted({s.frame for s in refiner.sightings}),
                                      view_spread_deg=round(_FITTERS[arm, "mount"].view_spread_deg, 1), head_frames=[v.frame for v in views],
                                      scene_matches_used=refiner.use_matches),
                        before=before, models={})
        best = min(before["held_out"]["object_outline_px_median"], after["mount"]["held_out"]["object_outline_px_median"])
        for kind in MODELS:
            fitter = _FITTERS[arm, kind]
            entry = fitter.record(solved[arm, kind]) | dict(after=after[kind])
            if kind != "mount":
                ok, reason = fitter.verdict(before, after["mount"], after[kind])
                entry |= dict(accepted=ok, reason=reason)
                if ok and after[kind]["held_out"]["object_outline_px_median"] < best:      # the best of the accepted models
                    best = after[kind]["held_out"]["object_outline_px_median"]
                    out[arm] |= dict(accepted=kind) | fitter.record(solved[arm, kind])
                log(f"{arm} {kind}: {'accepted' if ok else 'REJECTED'}: {reason}")
            out[arm]["models"][kind] = entry
            log(f"{arm} {kind}: {json.dumps({k: v for k, v in entry.items() if k != 'after'})}\n"
                f"{arm} {kind}: held out {json.dumps(after[kind]['held_out'])}")
        log(f"{arm}: before, held out {json.dumps(before['held_out'])}")
    out_file.write_text(json.dumps(out, indent=1))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("--objects", type=Path, required=True, help="objects.json of the episode's scene")
    args = ap.parse_args()
    fit(Episode(args.episode), args.objects)


if __name__ == "__main__":
    main()
