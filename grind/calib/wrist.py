"""Wrist camera calibration: intrinsics and the fixed camera-in-gripper transform of each arm.

Starts from the station model (`{arm}_camera` link, D405 at 640x480) and corrects it with two kinds of evidence:

* fingers - the gripper's own fingers are at the bottom of every wrist image.  Their pose relative to the camera
  depends only on the mount and the gripper opening, so the rendered finger outlines must match the finger
  masks (`grind.calib.robot_masks`) at every opening.  Strong on the mount, weak on the focal length.
* static scene - SIFT matches between wrist frames taken from different places obey the epipolar geometry
  that FK + mount + focal length predict.  Strong on rotation and focal length; only used when the scene has
  enough distinctive texture (a share of the matches must already agree with the station model).

Both are in pixels and are minimised together; a third of each is held out for the reported residuals.

    python -m grind.calib.wrist episodes/bimanual-yam/000826 [--full]

Default (reference fit): start from the reference mount of `grind.robots.reference` and fit a small delta with a
prior toward it (`DELTA_SIGMA`), one short Nelder-Mead.  `--full` fits from the station model (CAD mount).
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
from ..robots import reference as reference_lib
from ..robots.yam import ARMS, YamStation
from .camera import Camera
from .head import MAX_SPEED, OUT_DIR
from .robot_masks import D405_FOCAL, load_masks
from .silhouette import RobotModel, boundary, boundary_distances, iou, render

# Parameters: rotation (rad) and shift (m) of the camera in the model's camera frame, log focal factor, and the
# delay of the image behind the joint state (frames).
STEP = np.array([0.01, 0.01, 0.01, 0.002, 0.002, 0.002, 0.02, 0.5])
MOUNT_SIGMA_M = 0.003          # how far the printed mount is trusted to follow its CAD position
FINGER_TRUNCATE_PX = 10.0
MATCH_TRUNCATE_PX = 5.0
MIN_AGREEING = 0.3             # share of matches within MATCH_TRUNCATE_PX under the station model to trust the scene
FINGER_ROWS = 330              # image rows below this are fingers: not searched for scene features
# Reference fit: expected spread of a station's mount around the reference (rotation rad, shift m, log focal) and
# the loss that one sigma costs.  The delay has its own weak prior (below) toward the reference delay.
DELTA_SIGMA = np.array([0.01, 0.01, 0.01, 0.002, 0.002, 0.002, 0.03])
PRIOR_WEIGHT = 0.1


@dataclass
class Evidence:
    """What one wrist camera saw in one episode."""
    arm: str
    shape: tuple[int, int]
    finger_frames: np.ndarray       # (F,) frame indices
    finger_masks: list[np.ndarray]
    finger_tris: list[np.ndarray]   # finger triangles in the model's camera frame
    states: np.ndarray              # (T, 14) the whole episode
    pairs: np.ndarray               # (M, 2) frame indices of each match
    uv: np.ndarray                  # (M, 2, 2) pixel in the first and in the second frame

    def split(self, held_out: bool) -> tuple[np.ndarray, np.ndarray]:
        """Indices of the finger frames and of the matches that are (not) held out: every third frame / pair."""
        f = np.arange(len(self.finger_frames)) % 3 == 2
        pair_id = np.unique(self.pairs, axis=0, return_inverse=True)[1].ravel()
        m = pair_id % 3 == 2
        return np.flatnonzero(f == held_out), np.flatnonzero(m == held_out)


def slow_frames(episode: Episode) -> np.ndarray:
    arm_joints = [i for i in range(episode.state.shape[1]) if i % 7 != 6]
    return np.flatnonzero(np.abs(np.gradient(episode.state[:, arm_joints], axis=0)).max(1) < MAX_SPEED)


def scene_matches(episode: Episode, station: YamStation, arm: str, step: int = 3, partners: int = 8):
    """SIFT matches between slow wrist frames whose cameras are 3-25 cm apart. Returns (pairs, uv)."""
    frames = slow_frames(episode)[::step]
    position = station.link_poses(episode.state[frames])[f"{arm}_camera"][:, :3, 3]
    sift, matcher = cv2.SIFT_create(3000, contrastThreshold=0.02), cv2.BFMatcher()
    features = []
    for image in episode.frames(f"{arm}_image", frames):
        region = np.zeros(image.shape[:2], np.uint8)
        region[:FINGER_ROWS * image.shape[0] // 480] = 255
        features.append(sift.detectAndCompute(cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), region))
    pairs, uv = [], []
    for a in range(len(frames)):
        far = np.linalg.norm(position[a + 1:] - position[a], axis=1)
        candidates = a + 1 + np.flatnonzero((far > 0.03) & (far < 0.25))
        for b in candidates[::max(1, len(candidates) // partners)]:
            (ka, da), (kb, db) = features[a], features[b]
            if da is None or db is None or len(ka) < 8 or len(kb) < 8:
                continue
            good = [m for m, n in matcher.knnMatch(da, db, k=2) if m.distance < 0.75 * n.distance]
            if len(good) >= 12:
                uv += [(ka[m.queryIdx].pt, kb[m.trainIdx].pt) for m in good]
                pairs += [(frames[a], frames[b])] * len(good)
    return np.array(pairs, int).reshape(-1, 2), np.array(uv, float).reshape(-1, 2, 2)


def gather(episode: Episode, station: YamStation, arm: str, n_finger_frames: int = 30) -> Evidence:
    masks = load_masks(episode, f"{arm}_image")
    usable = np.array([f for f, m in masks.items() if m.sum() > 1500])
    opening = episode.state[usable, 7 * ARMS.index(arm) + 6]
    order = np.argsort(opening, kind="stable")                    # spread the frames over the gripper openings
    chosen = np.sort(usable[order[np.linspace(0, len(order) - 1, min(n_finger_frames, len(order))).round().astype(int)]])
    robot = RobotModel(station, cell=0.001)
    tris = []
    for f in chosen:
        cam_T = np.linalg.inv(station.link_poses(episode.state[f])[f"{arm}_camera"][0])
        t = np.concatenate([robot.triangles(episode.state[f], f"{arm}_tip_{side}") for side in ("left", "right")])
        tris.append(t @ cam_T[:3, :3].T + cam_T[:3, 3])
    pairs, uv = scene_matches(episode, station, arm)
    return Evidence(arm, masks[int(chosen[0])].shape, chosen, [masks[int(f)] for f in chosen], tris, episode.state, pairs, uv)


def mount(p: np.ndarray) -> np.ndarray:
    """4x4 pose of the real camera in the model's camera frame."""
    X = np.eye(4)
    X[:3, :3] = cv2.Rodrigues(np.asarray(p[:3], float))[0]
    X[:3, 3] = p[3:6]
    return X


def camera_in_model_frame(p: np.ndarray, shape: tuple[int, int]) -> Camera:
    return Camera.centred(shape[1], shape[0], D405_FOCAL * shape[1] / 640 * float(np.exp(p[6])), mount(p))


def finger_outline_px(ev: Evidence, p: np.ndarray, idx: np.ndarray, truncate: float = np.inf) -> np.ndarray:
    """Per finger frame, the mean symmetric distance between rendered and segmented finger outlines."""
    cam = camera_in_model_frame(p, ev.shape)
    out = []
    for i in idx:
        to_mask, to_model = boundary_distances(render(cam, ev.finger_tris[i]), ev.finger_masks[i])
        if len(to_mask) == 0 or len(to_model) == 0:
            out.append(min(truncate, float(np.hypot(*ev.shape))))
        else:
            out.append(0.5 * (np.minimum(to_mask, truncate).mean() + np.minimum(to_model, truncate).mean()))
    return np.array(out)


def epipolar_px(ev: Evidence, station: YamStation, p: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Per match, the Sampson distance (pixels) to the epipolar geometry predicted by FK, mount and focal length."""
    frames, inverse = np.unique(ev.pairs[idx], return_inverse=True)
    t = np.clip(frames - p[7], 0, len(ev.states) - 1)                 # the image shows the robot p[7] frames ago
    lo = np.floor(t).astype(int)
    hi = np.minimum(lo + 1, len(ev.states) - 1)
    states = ev.states[lo] + (t - lo)[:, None] * (ev.states[hi] - ev.states[lo])
    C = station.link_poses(states)[f"{ev.arm}_camera"] @ mount(p)
    a, b = inverse.reshape(-1, 2).T
    T = np.linalg.inv(C[a]) @ C[b]                                    # points of the second camera in the first
    R, tr = T[:, :3, :3], T[:, :3, 3]
    tr = tr / np.maximum(np.linalg.norm(tr, axis=1, keepdims=True), 1e-9)
    E = np.cross(tr[:, None, :], R.transpose(0, 2, 1)).transpose(0, 2, 1)     # [t]x R, column by column
    cam = camera_in_model_frame(p, ev.shape)
    x = np.concatenate([(ev.uv[idx] - [cam.cx, cam.cy]) / cam.fx, np.ones((len(idx), 2, 1))], axis=2)
    xa, xb = x[:, 0], x[:, 1]
    Exb = np.einsum("nij,nj->ni", E, xb)
    Etxa = np.einsum("nji,nj->ni", E, xa)
    return cam.fx * np.abs((xa * Exb).sum(1)) / np.sqrt(Exb[:, 0] ** 2 + Exb[:, 1] ** 2 + Etxa[:, 0] ** 2 + Etxa[:, 1] ** 2)


def scene_is_usable(ev: Evidence, station: YamStation) -> bool:
    if len(ev.pairs) < 500:
        return False
    return float((epipolar_px(ev, station, np.zeros(8), np.arange(len(ev.pairs))) < MATCH_TRUNCATE_PX).mean()) > MIN_AGREEING


def solve(ev: Evidence, station: YamStation, use_scene: bool, log=print, reference: np.ndarray | None = None) -> np.ndarray:
    """Full fit from the station model, or (`reference`: a correction vector) a small delta from the reference."""
    fingers, matches = ev.split(held_out=False)

    def loss(p):
        total = np.minimum(finger_outline_px(ev, p, fingers, FINGER_TRUNCATE_PX), FINGER_TRUNCATE_PX).mean()
        if use_scene:
            total += np.minimum(epipolar_px(ev, station, p, matches), MATCH_TRUNCATE_PX).mean()
        if reference is not None:
            return total + PRIOR_WEIGHT * (((p[:7] - reference[:7]) / DELTA_SIGMA) ** 2).sum() \
                + PRIOR_WEIGHT * ((p[7] - reference[7]) / 3.0) ** 2
        return total + ((p[3:6] / MOUNT_SIGMA_M) ** 2).sum() * 0.1 + (p[7] / 3.0) ** 2 * 0.1

    n = 8 if use_scene else 7                    # without scene matches nothing measures the delay
    p = np.zeros(8) if reference is None else np.asarray(reference, float).copy()
    rounds, step = (3, STEP) if reference is None else (2, STEP / 2)
    for round_ in range(rounds):
        simplex = np.vstack([p[:n], p[:n] + np.diag(step[:n] / 2 ** round_)])
        r = minimize(lambda q: loss(np.concatenate([q, p[n:]])), p[:n], method="Nelder-Mead",
                     options=dict(initial_simplex=simplex, xatol=1e-5, fatol=1e-4, maxfev=1500))
        p[:n] = r.x
        log(f"{ev.arm} polish {round_}: loss {r.fun:.3f}, {r.nfev} evaluations")
    return p


def residuals(ev: Evidence, station: YamStation, p: np.ndarray, use_scene: bool) -> dict:
    out = {}
    for name, held_out in (("fit", False), ("held_out", True)):
        fingers, matches = ev.split(held_out)
        cam = camera_in_model_frame(p, ev.shape)
        ious = [iou(render(cam, ev.finger_tris[i]), ev.finger_masks[i]) for i in fingers]
        outline = finger_outline_px(ev, p, fingers)
        row = dict(finger_frames=len(fingers), finger_outline_px_median=round(float(np.median(outline)), 2),
                   finger_outline_px_worst=round(float(outline.max()), 2), finger_iou_median=round(float(np.median(ious)), 3))
        if len(matches):
            e = epipolar_px(ev, station, p, matches)
            row.update(matches=len(matches), epipolar_px_median=round(float(np.median(e)), 2),
                       matches_within_2px=round(float((e < 2).mean()), 3))
        out[name] = row
    out["scene_matches_used"] = use_scene
    return out


def calibrate_arm(episode: Episode, station: YamStation, arm: str, log=print,
                  reference: dict | None = None) -> tuple[dict, Evidence, np.ndarray]:
    """`reference`: a `grind.robots.reference` record to fit a small delta from; None: the full fit."""
    ev = gather(episode, station, arm)
    use_scene = scene_is_usable(ev, station)
    log(f"{arm}: {len(ev.finger_frames)} finger frames, {len(ev.pairs)} scene matches ({'used' if use_scene else 'not used'})")
    start = None if reference is None else reference_lib.wrist_vector(reference, arm)
    p = solve(ev, station, use_scene, log, reference=start)
    cam = camera_in_model_frame(p, ev.shape)
    flange_T_model = np.linalg.inv(station.link_poses(np.zeros(14))[f"{arm}_gripper"][0]) @ \
        station.link_poses(np.zeros(14))[f"{arm}_camera"][0]
    record = dict(
        intrinsics=dict(width=cam.width, height=cam.height, fx=cam.fx, fy=cam.fy, cx=cam.cx, cy=cam.cy, k1=0.0),
        T_gripper_cam=(flange_T_model @ mount(p)).tolist(),          # optical frame in the `{arm}_gripper` (flange) frame
        correction=dict(rotation_deg=np.degrees(p[:3]).round(3).tolist(), shift_mm=(p[3:6] * 1000).round(2).tolist(),
                        focal_px=round(cam.fx, 2), image_delay_frames=round(float(p[7]), 2)),
        station_model=residuals(ev, station, np.zeros(8), use_scene), calibrated=residuals(ev, station, p, use_scene),
        method="full" if reference is None else "reference")
    if start is not None:
        record["reference_model"] = residuals(ev, station, start, use_scene)
    return record, ev, p


def mounted_camera(record: dict, arm: str) -> Camera:
    """The calibrated wrist camera of `arm` as mounted: its pose is in the `{arm}_gripper` (flange) frame."""
    k = record[arm]["intrinsics"]
    return Camera(k["width"], k["height"], k["fx"], k["fy"], k["cx"], k["cy"], np.array(record[arm]["T_gripper_cam"]), k["k1"])


def wrist_camera(record: dict, station: YamStation, state: np.ndarray, arm: str) -> Camera:
    """The calibrated wrist camera of `arm`, posed in the station frame for one state (14,)."""
    mounted = mounted_camera(record, arm)
    return mounted.moved(station.link_poses(state)[f"{arm}_gripper"][0] @ mounted.T_station_cam)


def overlay(episode: Episode, ev: Evidence, p: np.ndarray, path: Path, n: int = 8):
    """Rendered finger outlines (green: calibrated, red: station model) and mask outlines (magenta)."""
    pick = np.linspace(0, len(ev.finger_frames) - 1, n).round().astype(int)
    tiles = []
    for i, image in zip(pick, episode.frames(f"{ev.arm}_image", ev.finger_frames[pick])):
        image = image.copy()
        image[boundary(ev.finger_masks[i])] = (255, 0, 255)
        image[boundary(render(camera_in_model_frame(np.zeros(8), ev.shape), ev.finger_tris[i]))] = (255, 0, 0)
        image[boundary(render(camera_in_model_frame(p, ev.shape), ev.finger_tris[i]))] = (0, 255, 0)
        cv2.putText(image, f"{ev.finger_frames[i]}{' held out' if i % 3 == 2 else ''}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 0), 2)
        tiles.append(image)
    sheet = np.concatenate([np.concatenate(tiles[:n // 2], 1), np.concatenate(tiles[n // 2:], 1)], 0)
    cv2.imwrite(str(path), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episodes", nargs="+", type=Path)
    ap.add_argument("--full", action="store_true", help="full fit from the station model instead of a delta from the reference")
    ap.add_argument("--reference", type=Path, default=None, help="reference file (default: the tracked bimanual YAM one)")
    args = ap.parse_args()
    reference = None if args.full else reference_lib.load(args.reference)
    station = YamStation()
    for folder in args.episodes:
        episode = Episode(folder)
        out = OUT_DIR / episode.meta["uid"].replace("/", "-")
        out.mkdir(parents=True, exist_ok=True)
        record = {}
        for arm in ARMS:
            record[arm], ev, p = calibrate_arm(episode, station, arm, reference=reference)
            overlay(episode, ev, p, out / f"wrist_overlay_{arm}.jpg")
            print(arm, json.dumps({k: record[arm][k] for k in ("correction", "station_model", "calibrated")}, indent=1))
        (out / "wrist.json").write_text(json.dumps(record, indent=1))
        print(out / "wrist.json")


if __name__ == "__main__":
    main()
