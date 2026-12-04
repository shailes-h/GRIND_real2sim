"""Head (top) camera calibration from the robot itself.

The robot is the only metric object in an episode: joint states + URDF give every link's pose in the station
frame, and SAM 3 gives the robot's outline in the head image (`grind.calib.robot_masks`, cached).  The fixed
camera's focal length and pose are the ones whose rendered robot silhouette matches those outlines over many
frames with the arms in different poses.  The spacing of the two arm bases is not the station model's on the
recorded rigs, so the position of the right arm base is solved for as well.

    python -m grind.calib.head episodes/bimanual-yam/000826 [more episodes of the same rig]

Search: differential evolution on silhouette IoU (half resolution, coarse meshes, a wide box around the
station model's nominal values), then Nelder-Mead on the symmetric outline distance in pixels (full
resolution, 2 mm meshes).  A third of the frames are held out and only used for the reported residuals.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing
from dataclasses import dataclass, replace
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import differential_evolution, minimize

from ..data.episode import Episode
from ..robots.yam import ARMS, TOP_CAMERA_LINK, YamStation
from .camera import Camera
from .robot_masks import ROOT, load_masks
from .silhouette import RobotModel, boundary, boundary_distances, distance_to, iou, render

CAM = "head_image"
OUT_DIR = ROOT / "runs/calib"
PIVOT = np.array([0.30, -0.305, 0.10])     # station-frame point the camera is rotated about: workspace centre
FOCAL_START = 550.0                         # px at 640 wide; centre of the searched range
# Parameters: camera rotation about the pivot (rad), camera shift in its own axes (m), log focal factor,
# right arm base offset in the station frame (m).  BOX is the searched range around the station model.
BOX = np.array([0.35, 0.35, 0.35, 0.30, 0.30, 0.45, 0.65, 0.10, 0.30, 0.06])
STEP = np.array([0.01, 0.01, 0.01, 0.01, 0.01, 0.02, 0.02, 0.01, 0.01, 0.01])   # initial simplex of the polish
TRUNCATE_PX = 15.0                          # outline distances are capped here: cables, missed arms, held objects
MAX_SPEED = 0.012                           # rad per frame; faster frames are blurred and sensitive to time offset
WORKERS = 16
_CABLE = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))


@dataclass
class View:
    """One calibration frame: where the robot is and what the camera saw."""
    uid: str
    frame: int
    state: np.ndarray
    mask: np.ndarray            # cleaned robot mask
    held_out: bool


def clean_mask(mask: np.ndarray) -> np.ndarray:
    """Remove what the robot model does not contain (cables: thinner than any link) and specks."""
    m = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_OPEN, _CABLE)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m)
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 400]
    return np.isin(labels, keep)


def select_views(episode: Episode, station: YamStation, n: int) -> list[View]:
    """`n` slow frames spread over the tool positions the episode visits; every third one is held out."""
    masks = load_masks(episode, CAM)
    speed = np.abs(np.gradient(episode.state[:, [i for i in range(14) if i % 7 != 6]], axis=0)).max(1)
    frames = np.array([f for f in masks if speed[f] < MAX_SPEED])
    tcp = station.tcp_poses(episode.state[frames])
    feature = np.concatenate([tcp[arm][:, :3, 3] for arm in ARMS], axis=1)
    chosen = [0]
    dist = np.linalg.norm(feature - feature[0], axis=1)
    while len(chosen) < min(n, len(frames)):       # farthest-point sampling
        chosen.append(int(dist.argmax()))
        dist = np.minimum(dist, np.linalg.norm(feature - feature[chosen[-1]], axis=1))
    return [View(episode.meta["uid"], int(f), episode.state[f], clean_mask(masks[int(f)]), held_out=k % 3 == 2)
            for k, f in enumerate(frames[chosen])]


def adjust(base: Camera, p: np.ndarray) -> Camera:
    """Camera `base` rotated by p[0:3] about PIVOT, shifted by p[3:6] in its own axes, focal scaled by exp(p[6])."""
    R = cv2.Rodrigues(np.asarray(p[:3], float))[0]
    c = base.to_camera(PIVOT)
    D = np.eye(4)
    D[:3, :3], D[:3, 3] = R, c - R @ c + p[3:6]
    s = float(np.exp(p[6]))
    return replace(base, fx=base.fx * s, fy=base.fy * s, T_station_cam=base.T_station_cam @ np.linalg.inv(D))


class Solver:
    def __init__(self, station: YamStation, views: list[View], base: Camera):
        self.base = base
        self.views = views
        self.tris = {}
        for name, cell in (("fine", 0.002), ("coarse", 0.008)):
            model = RobotModel(station, cell)
            self.tris[name] = [[model.triangles(v.state, arm) for arm in ARMS] for v in views]
        self.half = [cv2.resize(v.mask.astype(np.uint8), None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA) > 0
                     for v in views]
        self.edge = [boundary(v.mask) for v in views]
        self.edge_dist = [distance_to(e) for e in self.edge]

    def _render(self, p: np.ndarray, i: int, detail: str, scale: float) -> np.ndarray:
        left, right = self.tris[detail][i]
        return render(adjust(self.base, p), np.concatenate([left, right + p[7:10]]), scale)

    def view_loss(self, kind: str, p: np.ndarray, i: int) -> float:
        if kind == "iou":
            return 1.0 - iou(self._render(p, i, "coarse", 0.5), self.half[i])
        e = boundary(self._render(p, i, "fine", 1.0))
        if not e.any():
            return TRUNCATE_PX
        to_mask = np.minimum(self.edge_dist[i][e], TRUNCATE_PX).mean()
        to_model = np.minimum(distance_to(e)[self.edge[i]], TRUNCATE_PX).mean()
        return 0.5 * (to_mask + to_model)

    def _loss(self, pool, p: np.ndarray, kind: str, idx: list[int]) -> float:
        return float(np.mean(pool.map(_view_loss, [(kind, p, i) for i in idx])))

    def search(self, pool, idx: list[int], seed: int = 0, log=print) -> np.ndarray:
        """Global stage: differential evolution on IoU over the whole BOX, on a dozen of the views."""
        few = idx[::max(1, len(idx) // 12)]
        de = differential_evolution(lambda p: self._loss(pool, p, "iou", few), list(zip(-BOX, BOX)), seed=seed,
                                    popsize=24, tol=1e-4, maxiter=400, polish=False, init="sobol")
        log(f"global search: IoU {1 - de.fun:.3f} on {len(few)} frames (half resolution), {de.nfev} evaluations")
        return de.x

    def polish(self, pool, p: np.ndarray, idx: list[int], log=print) -> np.ndarray:
        """Local stage: Nelder-Mead on the outline distance, restarted until it stops improving."""
        for round_ in range(4):
            simplex = np.vstack([p, p + np.diag(STEP / 2 ** round_)])
            r = minimize(lambda q: self._loss(pool, q, "outline", idx), p, method="Nelder-Mead",
                         options=dict(initial_simplex=simplex, xatol=1e-4, fatol=1e-3, maxfev=1200))
            log(f"polish {round_}: outline distance {r.fun:.2f} px on {len(idx)} frames, {r.nfev} evaluations")
            p = r.x
        return p

    def solve(self, start: np.ndarray | None = None, log=print) -> np.ndarray:
        """Parameter vector (see BOX) fitted on the views that are not held out; `start` skips the global stage."""
        global _SOLVER
        _SOLVER = self
        fit = [i for i, v in enumerate(self.views) if not v.held_out]
        with multiprocessing.get_context("fork").Pool(WORKERS) as pool:     # forked workers share the solver's arrays
            p = self.polish(pool, self.search(pool, fit, log=log) if start is None else np.asarray(start, float), fit, log)
        if (np.abs(p) > 0.98 * BOX).any():
            log("WARNING: solution on the edge of the search box")
        return p


_SOLVER: Solver | None = None


def _view_loss(args) -> float:
    return _SOLVER.view_loss(*args)


def residuals(station: YamStation, camera: Camera, views: list[View]) -> list[dict]:
    """Per view, the exact (full mesh) silhouette against the mask: IoU and outline distances in pixels."""
    model = RobotModel(station)
    out = []
    for v in views:
        sil = render(camera, model.triangles(v.state))
        to_mask, to_model = boundary_distances(sil, v.mask)
        d = np.concatenate([to_mask, to_model])
        out.append(dict(uid=v.uid, frame=v.frame, held_out=v.held_out, iou=round(iou(sil, v.mask), 4),
                        outline_mean_px=round(float(d.mean()), 2), outline_median_px=round(float(np.median(d)), 2),
                        outline_p90_px=round(float(np.percentile(d, 90)), 2)))
    return out


def summary(rows: list[dict]) -> dict:
    keys = ("iou", "outline_mean_px", "outline_median_px", "outline_p90_px")
    return dict(n=len(rows), **{k: round(float(np.median([r[k] for r in rows])), 3) for k in keys},
                worst_outline_mean_px=max(r["outline_mean_px"] for r in rows), worst_iou=min(r["iou"] for r in rows))


def overlay(station: YamStation, camera: Camera, episode: Episode, views: list[View], path: Path, cols: int = 4):
    """Contact sheet: model outline (green) and mask outline (magenta) on the recorded frames."""
    model = RobotModel(station)
    tiles = []
    for v, image in zip(views, episode.frames(CAM, [v.frame for v in views])):
        image = image.copy()
        image[boundary(v.mask)] = (255, 0, 255)
        image[boundary(render(camera, model.triangles(v.state)))] = (0, 255, 0)
        cv2.putText(image, f"{v.frame}{' held out' if v.held_out else ''}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                    (255, 255, 0), 2)
        tiles.append(image)
    tiles += [np.zeros_like(tiles[0])] * (-len(tiles) % cols)
    sheet = np.concatenate([np.concatenate(tiles[i:i + cols], 1) for i in range(0, len(tiles), cols)], 0)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def nominal_camera(station: YamStation, width: int, height: int) -> Camera:
    """The station model's head camera pose with the centre of the searched focal range."""
    T = station.link_poses(np.zeros(14))[TOP_CAMERA_LINK][0]
    return Camera.centred(width, height, FOCAL_START * width / 640, T)


def calibrate(episodes: list[Episode], n_views: int = 36, log=print) -> dict:
    """One camera for all the given episodes (they must share the rig). Returns the calibration record."""
    nominal = YamStation()
    views = [v for ep in episodes for v in select_views(ep, nominal, n_views)]
    h, w = views[0].mask.shape
    base = nominal_camera(nominal, w, h)
    p = Solver(nominal, views, base).solve(log=log)
    camera, station = adjust(base, p), YamStation(right_base_offset=p[7:10])
    rows = residuals(station, camera, views)
    return dict(camera=camera.to_dict(), right_base_offset=p[7:10].tolist(), episodes=[ep.meta["uid"] for ep in episodes],
                fit=summary([r for r in rows if not r["held_out"]]),
                held_out=summary([r for r in rows if r["held_out"]]), frames=rows)


def load(path: Path | str) -> tuple[Camera, YamStation]:
    """A head calibration file -> the camera and the station with the measured arm spacing."""
    record = json.loads(Path(path).read_text())
    return Camera.from_dict(record["camera"]), YamStation(right_base_offset=record["right_base_offset"])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+", type=Path, help="episode folders recorded on one rig")
    ap.add_argument("--views", type=int, default=36, help="calibration frames per episode")
    args = ap.parse_args()
    episodes = [Episode(p) for p in args.episodes]
    name = "+".join(ep.meta["uid"].replace("/", "-") for ep in episodes)
    record = calibrate(episodes, args.views)
    out = OUT_DIR / name / "head.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(record, indent=1))
    camera, station = load(out)
    for ep in episodes:
        views = select_views(ep, station, args.views)
        overlay(station, camera, ep, views[:16], out.parent / f"head_overlay_{ep.meta['uid'].replace('/', '-')}.jpg")
    print(json.dumps({k: record[k] for k in ("camera", "right_base_offset", "fit", "held_out")}))
    print(out)


if __name__ == "__main__":
    main()
