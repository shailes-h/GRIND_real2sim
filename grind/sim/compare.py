"""Compare a replay with its recording: joint and tool tracking, robot silhouettes, side-by-side video.

    python -m grind.sim.compare episodes/bimanual-yam/000826 runs/replay/000826

Reads what `grind.sim.replay` wrote and adds to the same folder:
    silhouette.json     robot mask of the simulated head camera against the SAM masks of the recording and
                        against the calibration's own rendering of the recorded pose
    side_by_side.mp4    recorded | simulated head camera
    contact_sheet.jpg   recorded frames with the simulated robot outline (green) and the SAM outline (magenta),
                        above the simulated frames
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import av
import cv2
import numpy as np

from ..calib import head
from ..calib.robot_masks import load_masks
from ..calib.silhouette import RobotModel, boundary, boundary_distances, iou, render
from ..data.episode import Episode
from ..robots.yam import ARMS, YamStation

HEAD = "head_image"


def _spread(x: np.ndarray) -> dict:
    return dict(rms=round(float(np.sqrt((x ** 2).mean())), 4), max=round(float(np.abs(x).max()), 4))


def tracking(replay_npz: Path | str, episode: Episode, station: YamStation) -> dict:
    """Simulated against recorded motion at the recorded frames.

    Arm joints in degrees, finger travel in mm (over all frames, and over the frames in which the gripper was
    not squeezing anything), tool-centre position in mm and orientation in degrees against forward kinematics
    of the recorded state.
    """
    run = np.load(replay_npz)
    steps = run["frame_step"]
    names = run["dof_names"].tolist()
    q = run["q"][steps]
    state = episode.state[:len(steps)]
    recorded = station.joint_values(state)
    recorded_tcp = station.tcp_poses(state)
    out = {}
    for a, arm in enumerate(ARMS):
        joints = {f"joint{i + 1}_deg": _spread(np.degrees(q[:, names.index(f"{arm}_joint{i + 1}")] - recorded[f"{arm}_joint{i + 1}"]))
                  for i in range(6)}
        finger = 1000 * (q[:, names.index(f"{arm}_joint7")] - recorded[f"{arm}_joint7"])
        free = ~run["blocked"][:, a]
        mirror = 1000 * (q[:, names.index(f"{arm}_joint8")] - q[:, names.index(f"{arm}_joint7")])
        tcp = run["tcp"][steps, a]
        turn = np.einsum("nji,njk->nik", recorded_tcp[arm][:, :3, :3], tcp[:, :3, :3])
        angle = np.degrees(np.arccos(np.clip((np.trace(turn, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        out[arm] = dict(**joints, finger_mm=_spread(finger), finger_free_mm=_spread(finger[free]),
                        finger_mirror_mm=_spread(mirror), blocked_frames=int((~free).sum()),
                        tcp_mm=_spread(1000 * np.linalg.norm(tcp[:, :3, 3] - recorded_tcp[arm][:, :3, 3], axis=1)),
                        tcp_deg=_spread(angle))
    return out


def decode(path: Path) -> list[np.ndarray]:
    with av.open(str(path)) as container:
        return [f.to_ndarray(format="rgb24") for f in container.decode(video=0)]


def silhouettes(episode: Episode, run: Path, n: int = 40) -> tuple[dict, list[int]]:
    """Robot outline of the simulated head camera on `n` frames spread over the replay.  Returns the report and the frames."""
    camera, station = head.load(head.OUT_DIR / episode.meta["uid"].replace("/", "-") / "head.json")
    packed = np.load(run / "head_mask.npz")
    h, w = packed["shape"]
    sam = load_masks(episode, HEAD)
    frames = np.array([f for f in sorted(sam) if f < len(packed["masks"])])
    frames = frames[np.linspace(0, len(frames) - 1, min(n, len(frames))).round().astype(int)]
    model = RobotModel(station)
    rows = []
    for f in frames:
        sim = np.unpackbits(packed["masks"][f])[:h * w].reshape(h, w).astype(bool)
        row = dict(frame=int(f))
        # the calibration's rasteriser fills every pixel a triangle touches; the renderer labels a pixel by its centre.
        # Rendering the model four times finer and keeping the pixels that are at least half covered removes that bias.
        fine = render(camera, model.triangles(episode.state[f]), scale=4)
        analytic = fine.reshape(h, 4, w, 4).mean(axis=(1, 3)) >= 0.5
        for name, other in (("sam", head.clean_mask(sam[int(f)])), ("model", analytic)):
            d = np.concatenate(boundary_distances(sim, other))
            row[name] = dict(iou=round(iou(sim, other), 4), outline_mean_px=round(float(d.mean()), 2),
                             outline_median_px=round(float(np.median(d)), 2), outline_p90_px=round(float(np.percentile(d, 90)), 2))
        rows.append(row)
    summary = {name: {k: round(float(np.median([r[name][k] for r in rows])), 3) for k in rows[0][name]}
               | dict(worst_iou=min(r[name]["iou"] for r in rows), worst_outline_mean_px=max(r[name]["outline_mean_px"] for r in rows))
               for name in ("sam", "model")}
    return dict(frames=len(rows), **summary, per_frame=rows), frames.tolist()


def side_by_side(episode: Episode, run: Path, real: list[np.ndarray], sim: list[np.ndarray]):
    with av.open(str(run / "side_by_side.mp4"), "w") as container:
        stream = container.add_stream("libx264", rate=episode.meta["fps"], options=dict(crf="18"))
        stream.height, stream.width, stream.pix_fmt = real[0].shape[0], 2 * real[0].shape[1], "yuv420p"
        for a, b in zip(real, sim):
            container.mux(stream.encode(av.VideoFrame.from_ndarray(np.concatenate([a, b], axis=1), format="rgb24")))
        container.mux(stream.encode())


def contact_sheet(episode: Episode, run: Path, real: list[np.ndarray], sim: list[np.ndarray], frames: list[int], n: int = 6):
    packed = np.load(run / "head_mask.npz")
    h, w = packed["shape"]
    sam = load_masks(episode, HEAD)
    top, bottom = [], []
    for f in np.array(frames)[np.linspace(0, len(frames) - 1, n).round().astype(int)]:
        image = real[f].copy()
        image[boundary(head.clean_mask(sam[int(f)]))] = (255, 0, 255)
        image[boundary(np.unpackbits(packed["masks"][f])[:h * w].reshape(h, w).astype(bool))] = (0, 255, 0)
        cv2.putText(image, str(f), (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        top.append(image)
        bottom.append(sim[f])
    sheet = np.concatenate([np.concatenate(top, 1), np.concatenate(bottom, 1)], 0)
    cv2.imwrite(str(run / "contact_sheet.jpg"), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("episode", type=Path)
    ap.add_argument("run", type=Path)
    args = ap.parse_args()
    episode = Episode(args.episode)
    report, frames = silhouettes(episode, args.run)
    (args.run / "silhouette.json").write_text(json.dumps(report, indent=1))
    print(json.dumps({k: v for k, v in report.items() if k != "per_frame"}, indent=1))
    sim = decode(args.run / f"{HEAD}.mp4")
    real = decode(episode.video(HEAD))[:len(sim)]
    side_by_side(episode, args.run, real, sim)
    contact_sheet(episode, args.run, real, sim, frames)


if __name__ == "__main__":
    main()
