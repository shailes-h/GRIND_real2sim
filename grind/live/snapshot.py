"""Frames of one rig camera as it sees the scene now (nothing moves).

    .venv-lerobot/bin/python -m grind.live.snapshot --out runs/live/scan/top_now.npz [--camera top] [--frames 30]

Writes `colour` (N, 480, 640, 3) uint8 and `depth` (N, 480, 640) uint16 raw sensor units, the format
`grind.tasks.plug_usb.measure --top-now` reads.  `--camera` is top, left_wrist or right_wrist (rig.json names).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--camera", choices=("top", "left_wrist", "right_wrist"), default="top")
    ap.add_argument("--frames", type=int, default=30)
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    args = ap.parse_args()

    import pyrealsense2 as rs
    rig = json.loads(args.rig.read_text())
    serial = rig["top_camera"] if args.camera == "top" else \
        {arm["side"]: arm["wrist_camera"] for arm in rig["arms"].values()}[args.camera.split("_")[0]]
    config = rs.config()
    config.enable_device(serial)
    config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
    config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    pipe = rs.pipeline()
    pipe.start(config)
    try:
        for _ in range(30):                     # auto exposure settles
            pipe.wait_for_frames()
        colour, depth = [], []
        for _ in range(args.frames):
            f = pipe.wait_for_frames()
            colour.append(np.asanyarray(f.get_color_frame().get_data()).copy())
            depth.append(np.asanyarray(f.get_depth_frame().get_data()).copy())
    finally:
        pipe.stop()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.out, colour=np.stack(colour), depth=np.stack(depth))
    print(f"{args.out}: {len(colour)} frames from {args.camera} ({serial})")


if __name__ == "__main__":
    main()
