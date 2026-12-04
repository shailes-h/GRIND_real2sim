"""Episode index over the RoboColosseum-25K open track.

One table for all embodiments: evaluation labels joined with the LeRobot v3
episode metadata (which data/video file an episode lives in, and where).
"""
from __future__ import annotations

import glob
from pathlib import Path

import pandas as pd

ROBOTS = ("franka", "bimanual-yam", "so101")
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / "data" / "RoboColosseum-25K"


def load_index(root: Path | str = DEFAULT_ROOT, robots=ROBOTS) -> pd.DataFrame:
    root = Path(root)
    out = []
    for rb in robots:
        base = root / "open-track" / rb
        ev = pd.read_parquet(base / "meta" / "robocolosseum" / "episodes.parquet")
        files = sorted(glob.glob(str(base / "meta" / "episodes" / "*" / "*.parquet")))
        meta = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
        meta = meta[[c for c in meta.columns if not c.startswith("stats/")]]
        df = ev.merge(meta, on="episode_index", how="inner", validate="one_to_one")
        df.insert(0, "robot", rb)
        out.append(df)
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "uid", df["robot"] + "/" + df["episode_index"].astype(str).str.zfill(6))
    return df


def success_subset(df: pd.DataFrame) -> pd.DataFrame:
    """Rollouts the evaluator scored 100 % and marked as a full success."""
    return df[(df["success"]) & (df["partial_success"] >= 1.0)].reset_index(drop=True)


def episode_files(row) -> dict:
    """Repo-relative paths of the files that hold one episode."""
    base = f"open-track/{row['robot']}"
    out = {"data": f"{base}/data/chunk-{int(row['data/chunk_index']):03d}/file-{int(row['data/file_index']):03d}.parquet"}
    for c in row.index:
        if c.startswith("videos/") and c.endswith("/chunk_index") and pd.notna(row[c]):
            key = c.split("/")[1]
            out[key] = f"{base}/videos/{key}/chunk-{int(row[c]):03d}/file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
    return out
