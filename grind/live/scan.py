"""Look at an object on the table from several close wrist-camera views and keep the RGB-D and joint states.

    .venv-lerobot/bin/python -m grind.live.scan --centre 0.26 -0.25 --axis-deg -104 --out runs/live/scan/hub [--dry-run]

The arm (by default the one whose base is nearer) puts its D405 at each view of a small dome over the object,
optical axis toward it, and records ten colour + depth frames there with both arms' joint angles; then it
returns to where it started.  The other arm does not move.  Every move goes through `grind.live.robot`'s checks;
a view without an IK solution or a safe path is skipped.  Nothing is touched: the fingertips stay `CLEARANCE`
above the object's top.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .robot import Rig, Unsafe

CLEARANCE = 0.05      # m, fingertips above the object's top
# (along the object's long axis, across it, height above the table), m; the camera looks at the centre
VIEWS = dict(
    # a long flat object: over its length and from both sides
    long=((0.0, 0.0, 0.22), (0.07, 0.0, 0.19), (-0.07, 0.0, 0.19), (0.0, 0.09, 0.17), (0.0, -0.09, 0.17),
          (0.11, 0.03, 0.15), (-0.11, -0.03, 0.15), (0.05, 0.08, 0.13), (-0.05, -0.08, 0.13)),
    # a small upright part: from above and from four sides at about 45 degrees
    small=((0.0, 0.0, 0.21), (0.0, 0.10, 0.17), (0.0, -0.10, 0.17), (0.10, 0.0, 0.17), (-0.10, 0.0, 0.17),
           (0.07, 0.07, 0.17), (-0.07, -0.07, 0.17)),
)


class Camera:
    def __init__(self, serial: str):
        import pyrealsense2 as rs
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        self.pipe = rs.pipeline()
        self.pipe.start(config)
        for _ in range(30):
            self.pipe.wait_for_frames()

    def grab(self, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
        colour, depth = [], []
        for _ in range(n):
            f = self.pipe.wait_for_frames()
            colour.append(np.asanyarray(f.get_color_frame().get_data()).copy())
            depth.append(np.asanyarray(f.get_depth_frame().get_data()).copy())
        depth = np.stack(depth).astype(float)
        depth[depth == 0] = np.nan
        return colour[-1], np.nan_to_num(np.nanmedian(depth, 0)).astype(np.uint16)

    def close(self):
        self.pipe.stop()


def views(centre: np.ndarray, axis_deg: float, table_z: float, preset: str = "long", aim: float = 0.01):
    u = np.array([np.cos(np.radians(axis_deg)), np.sin(np.radians(axis_deg)), 0.0])
    n = np.array([-u[1], u[0], 0.0])
    target = np.array([centre[0], centre[1], table_z + aim])
    for along, across, height in VIEWS[preset]:
        yield target + along * u + across * n + np.array([0, 0, height - aim]), target


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--centre", type=float, nargs=2, required=True, help="object centre x y in the station frame, m")
    ap.add_argument("--axis-deg", type=float, default=0.0, help="direction of the object's long axis in the station frame")
    ap.add_argument("--top", type=float, default=0.03, help="height of the object's top above the table, m")
    ap.add_argument("--table-z", type=float, default=0.006)
    ap.add_argument("--arm", choices=("left", "right"))
    ap.add_argument("--preset", choices=sorted(VIEWS), default="long")
    ap.add_argument("--clearance", type=float, default=CLEARANCE, help="fingertips above the object top, m")
    ap.add_argument("--aim", type=float, default=0.01, help="height above the table the camera looks at, m")
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    rig_info = json.loads(args.rig.read_text())
    rig = Rig(table_z=args.table_z)
    centre = np.array(args.centre)
    start = rig.state()
    bases = {a: rig.pose(f"{a}_base", start)[:2, 3] for a in ("left", "right")}
    arm = args.arm or min(bases, key=lambda a: np.linalg.norm(bases[a] - centre))
    keep_above = args.table_z + args.top + args.clearance
    rig.keep_out = (centre, 0.10)
    print(f"scanning with the {arm} arm; fingertips kept above z = {keep_above:.3f}", flush=True)
    a = 0 if arm == "left" else 7
    plans, state = [], start.copy()
    for k, (eye, target) in enumerate(views(centre, args.axis_deg, args.table_z, args.preset, args.aim)):
        try:
            q = rig.ik_look(arm, state, eye, target)
            s = state.copy()
            s[a:a + 6] = q
            rig.check(arm, s[None], keep_above)
            plans.append((k, q))
            state = s
            print(f"view {k}: eye {eye.round(3)} -> q {q.round(3)}", flush=True)
        except Unsafe as e:
            print(f"view {k}: skipped ({e})", flush=True)
    if args.dry_run:
        return
    serial = next(v["wrist_camera"] for v in rig_info["arms"].values() if v["side"] == arm)
    wrist, top = Camera(serial), Camera(rig_info["top_camera"])
    args.out.mkdir(parents=True, exist_ok=True)
    record, log = dict(arm=arm, serial=serial, start=start.tolist(), views=[]), []
    try:
        for k, q in plans:
            try:
                rig.move(arm, q, keep_above, log)
            except Unsafe as e:
                print(f"view {k}: move stopped ({e}); returning", flush=True)
                break
            time.sleep(0.8)
            colour, depth = wrist.grab()
            top_colour, top_depth = top.grab(5)
            s = rig.state()
            np.savez_compressed(args.out / f"view_{k:02d}.npz", colour=colour, depth=depth, state=s,
                                top_colour=top_colour, top_depth=top_depth)
            record["views"].append(dict(view=k, state=s.tolist()))
            print(f"view {k}: captured", flush=True)
    finally:
        rig.move(arm, start[a:a + 6], None, log)
        wrist.close()
        top.close()
        (args.out / "scan.json").write_text(json.dumps(record, indent=1))
        (args.out / "motion_log.json").write_text(json.dumps(log))
    print(f"done: {len(record['views'])} views in {args.out}")


if __name__ == "__main__":
    main()
