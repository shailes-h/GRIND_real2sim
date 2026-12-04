"""Extract episodes from the local dataset copy into per-episode folders.

    python -m grind.data.extract bimanual-yam/000826 bimanual-yam/004248
"""
from __future__ import annotations

import argparse
from pathlib import Path

from .episode import extract_episode
from .index import DEFAULT_ROOT, load_index

REPO = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("uids", nargs="+", help="robot/episode, e.g. bimanual-yam/000826")
    ap.add_argument("--root", type=Path, default=DEFAULT_ROOT, help="dataset root")
    ap.add_argument("--out", type=Path, default=REPO / "episodes", help="output folder")
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args()

    robots = sorted({u.split("/")[0] for u in a.uids})
    df = load_index(a.root, robots).set_index("uid", drop=False)
    for uid in a.uids:
        if uid not in df.index:
            raise SystemExit(f"{uid}: not in the dataset index")
        d = extract_episode(df.loc[uid], a.out / uid, a.root, a.overwrite)
        print(d)


if __name__ == "__main__":
    main()
