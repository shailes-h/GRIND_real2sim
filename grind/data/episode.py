"""Pull one episode out of the shared LeRobot v3 files into a small folder.

LeRobot v3 packs many episodes into each parquet/mp4, so a replay job would
otherwise seek into 500 MB videos.  Extraction is done once per episode with
pyarrow row filtering and an ffmpeg seek; everything downstream reads the
per-episode folder only.
"""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.dataset as pads

from .index import DEFAULT_ROOT, episode_files

CAM_PREFIX = "observation.images."


def extract_episode(row, out_dir: Path | str, root: Path | str = DEFAULT_ROOT, overwrite=False) -> Path:
    root, out_dir = Path(root), Path(out_dir)
    done = out_dir / "episode.json"
    if done.exists() and not overwrite:
        return out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    files = episode_files(row)

    tbl = pads.dataset(root / files["data"]).to_table(filter=pads.field("episode_index") == int(row["episode_index"]))
    tbl = tbl.sort_by("frame_index")
    arrs = {}
    for name in ("observation.state", "action", "observation.cartesian_position", "observation.capture_timestamp", "timestamp"):
        if name in tbl.column_names:
            arrs[name.replace("observation.", "")] = np.asarray(tbl[name].to_pylist(), dtype=np.float64)
    np.savez_compressed(out_dir / "traj.npz", **arrs)
    n = len(tbl)

    cams = {}
    for key, rel in files.items():
        if not key.startswith(CAM_PREFIX):
            continue
        cam = key[len(CAM_PREFIX):]
        t0 = float(row[f"videos/{key}/from_timestamp"])
        dst = out_dir / f"{cam}.mp4"
        # Re-encode so frame 0 of the clip is exactly frame 0 of the episode
        # (stream copy would snap to the previous keyframe).
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-ss", f"{t0:.6f}", "-i", str(root / rel), "-frames:v", str(n),
             "-c:v", "libx264", "-crf", "16", "-preset", "veryfast", "-pix_fmt", "yuv420p", "-an", str(dst)],
            check=True)
        cams[cam] = dst.name

    keep = ["uid", "robot", "episode_index", "policy", "model_kind", "action_space", "control_hz", "instruction",
            "scene", "site", "partial_success", "success", "evaluator_note", "task_difficulty", "frames",
            "capture_span_s", "comparison_id", "side"]
    meta = {k: (row[k].item() if hasattr(row[k], "item") else row[k]) for k in keep if k in row.index}
    meta = {k: (None if isinstance(v, float) and v != v else v) for k, v in meta.items()}
    meta.update(n_frames=n, cameras=cams, fps=int(row["control_hz"]))
    done.write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    return out_dir


class Episode:
    def __init__(self, folder: Path | str):
        self.dir = Path(folder)
        self.meta = json.loads((self.dir / "episode.json").read_text())
        z = np.load(self.dir / "traj.npz")
        self.state = z["state"]
        self.action = z["action"]
        self.capture_t = z["capture_timestamp"].reshape(-1) if "capture_timestamp" in z else None
        self.cartesian = z["cartesian_position"] if "cartesian_position" in z else None

    def __len__(self):
        return len(self.state)

    @property
    def robot(self):
        return self.meta["robot"]

    def video(self, cam):
        return self.dir / self.meta["cameras"][cam]

    def frames(self, cam, idx):
        """Decode selected frames (RGB uint8) of one camera."""
        import av
        want = set(int(i) for i in idx)
        got = {}
        with av.open(str(self.video(cam))) as c:
            for i, f in enumerate(c.decode(video=0)):
                if i in want:
                    got[i] = f.to_ndarray(format="rgb24")
                    if len(got) == len(want):
                        break
        return [got[int(i)] for i in idx if int(i) in got]
