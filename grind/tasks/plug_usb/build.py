"""Gather everything the plug_usb simulation needs into one scene.json (pure Python, no simulator).

    python -m grind.tasks.plug_usb.build --dataset datasets/live/usb_plug --out runs/live/scenes/plug_usb

Inputs, all produced automatically on the rig:
  runs/live/rig/rig.json, calibration.json      cameras and their factory intrinsics; top camera and right base
  runs/live/scenes/plug_usb/hub_poses.json      hub pose at the episode's start and end and now (top image fit)
  runs/live/scan/hub                            wrist scan of the hub -> `measure.HUB` sizes
  the ground-truth episode                      the joint trajectory to replay and the robot's start pose

scene.json holds the table height, the hub's start pose (x, y, yaw on the table), the robot start pose, the
recorded trajectory (state, 30 Hz), the cameras (top camera pose and intrinsics; wrist camera intrinsics), and
the asset paths.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from ...live.episode import LiveEpisode
from ...robots.urdf import Urdf
from .assets import PORT_CAVITY, build_hub_assembly, build_robot_urdf
from .measure import HUB, TABLE_PLANE


def build(dataset: Path, rig: Path, calibration: Path, poses: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    assets = out / "assets"
    assets.mkdir(exist_ok=True)
    cal = json.loads(calibration.read_text())
    info = build_hub_assembly(assets / "hub_assembly.usda")
    urdf = build_robot_urdf(assets / "robot.urdf", cal)
    ep = LiveEpisode(dataset, rig)
    hub = json.loads(poses.read_text())
    start = hub["gt_initial"]
    a, b, c = TABLE_PLANE
    table_z = a * start["x"] + b * start["y"] + c
    camera_joint = {j.child: j for j in Urdf(urdf).joints.values()}

    def link_path(link: str) -> str:
        """The link's prim path below the imported robot's geometry root: the chain of links from the base."""
        chain = [link]
        while chain[-1] in camera_joint:
            chain.append(camera_joint[chain[-1]].parent)
        return "/".join(reversed(chain))

    def wrist(arm: str) -> dict:
        """Wrist camera: optical frame = the URDF camera link, refined by the measured mount correction."""
        correction = np.array(cal.get("wrist_mount_correction", {}).get(arm, {}).get("correction", np.eye(4)))
        return dict(link=link_path(f"{arm}_camera"), T_link_cam=correction.round(6).tolist(),
                    T_flange_cam=(np.asarray(camera_joint[f"{arm}_camera"].origin) @ correction).round(6).tolist(),
                    **{k: ep.lens(arm)[k] for k in ("width", "height", "fx", "fy", "cx", "cy")})

    scene = dict(
        table_z=float(table_z),
        hub=dict(x=start["x"], y=start["y"], yaw=start["yaw"], final=hub["gt_final"], now=hub.get("live"), size=HUB["size"],
                 ports=HUB["ports"], start_port=HUB["plug_port"], port_cavity=PORT_CAVITY),
        cable=dict(joints=info["cable_joints"], start_angles=info["initial_cable_angles"]),
        robot=dict(urdf=str(urdf.resolve()), start_state=ep.state[0].tolist(),
                   finger_stroke=float(Urdf(urdf).joints["left_joint7"].upper)),
        trajectory=dict(fps=ep.fps, state=ep.state.round(5).tolist(), action=ep.action.round(5).tolist()),
        cameras=dict(top=dict(T_station_cam=cal["T_station_top"], **{k: ep.lens("top")[k] for k in ("width", "height", "fx", "fy", "cx", "cy")}),
                     **{f"{arm}_wrist": wrist(arm) for arm in ("left", "right")}),
        assets=dict(hub_assembly=str((assets / "hub_assembly.usda").resolve())),
        source=dict(dataset=str(dataset), calibration=str(calibration), hub_poses=str(poses)),
    )
    (out / "scene.json").write_text(json.dumps(scene))
    return scene


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dataset", type=Path, required=True)
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    ap.add_argument("--calibration", type=Path, default=Path("runs/live/rig/calibration.json"))
    ap.add_argument("--poses", type=Path, default=Path("runs/live/scenes/plug_usb/hub_poses.json"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    s = build(args.dataset, args.rig, args.calibration, args.poses, args.out)
    print(f"table z {s['table_z']:.4f}; hub start {s['hub']['x']:.4f} {s['hub']['y']:.4f} yaw {np.degrees(s['hub']['yaw']):.1f} deg; "
          f"{len(s['trajectory']['state'])} frames")


if __name__ == "__main__":
    main()
