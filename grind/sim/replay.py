"""Replay a recorded episode on the simulated station and record what the simulated robot did.

    $GRIND_ISAACSIM6_PYTHON -m grind.sim.replay episodes/bimanual-yam/000826 --out runs/replay/000826

Writes to --out:
    replay.npz      per physics step: time, joint positions and targets, tool-centre poses; the step of each frame
    tracking.json   simulated against recorded motion (see `grind.sim.compare.tracking`)
    <camera>.mp4    the replay seen by the calibrated head and wrist cameras, one image per recorded frame
    head_mask.npz   robot mask of every head image (bit-packed)

Needs the head and wrist calibration of the episode (`grind.calib.head`, `grind.calib.wrist`).
"""
import argparse
import json
import os
import time
import traceback
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
parser.add_argument("episode", type=Path)
parser.add_argument("--out", type=Path, required=True)
parser.add_argument("--table-z", type=float, default=None, help="height of the supporting plane in the station frame (m)")
parser.add_argument("--seconds", type=float, default=None, help="replay only this much of the recording")
parser.add_argument("--no-render", action="store_true", help="physics only: no videos, no mask")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import av
import carb
import isaacsim.core.experimental.utils.app as app_utils
import numpy as np
from isaacsim.core.experimental.prims import RigidPrim
from isaacsim.core.simulation_manager import SimulationManager
from scipy.spatial.transform import Rotation

from grind.calib import head
from grind.calib.camera import Camera
from grind.data.episode import Episode
from grind.robots.sim_urdf import ARMS, FLANGE_T_TCP
from grind.sim import station as sim_station
from grind.sim.cameras import Renderer, add_camera
from grind.sim.compare import tracking
from grind.sim.control import PHYSICS_DT, Reference

HEAD = "head_image"


def poses(prims: RigidPrim) -> np.ndarray:
    """(N, 4, 4) world poses of rigid bodies."""
    position, quaternion = (a.numpy() for a in prims.get_world_poses())
    T = np.tile(np.eye(4), (len(position), 1, 1))
    T[:, :3, :3] = Rotation.from_quat(quaternion, scalar_first=True).as_matrix()
    T[:, :3, 3] = position
    return T


class Video:
    def __init__(self, path: Path, fps: int, width: int, height: int):
        self.container = av.open(str(path), "w")
        self.stream = self.container.add_stream("libx264", rate=fps, options=dict(crf="16", preset="medium"))
        self.stream.width, self.stream.height, self.stream.pix_fmt = width, height, "yuv420p"

    def write(self, image: np.ndarray):
        self.container.mux(self.stream.encode(av.VideoFrame.from_ndarray(image, format="rgb24")))

    def close(self):
        self.container.mux(self.stream.encode())
        self.container.close()


def main():
    episode = Episode(args.episode)
    calib = head.OUT_DIR / episode.meta["uid"].replace("/", "-")
    head_camera, station = head.load(calib / "head.json")
    reference = Reference.from_episode(episode, station)
    n_frames = len(episode) if args.seconds is None else \
        int(np.searchsorted(episode.capture_t - episode.capture_t[0], args.seconds, side="right"))
    n_steps = int(reference.frame_step[n_frames - 1])
    args.out.mkdir(parents=True, exist_ok=True)

    scene = sim_station.Scene() if args.table_z is None else sim_station.Scene(table_z=args.table_z)
    stage = sim_station.build(station, scene)
    cameras = {HEAD: ("/World/head_camera", head_camera)}
    if not args.no_render:
        wrist = json.loads((calib / "wrist.json").read_text())
        for arm in ARMS:        # wrist cameras are children of the flange link and ride with it
            k = wrist[arm]["intrinsics"]
            mounted = Camera(k["width"], k["height"], k["fx"], k["fy"], k["cx"], k["cy"], np.array(wrist[arm]["T_gripper_cam"]), k["k1"])
            cameras[f"{arm}_image"] = (f"{sim_station.link_prim(stage, f'{arm}_gripper').GetPath()}/wrist_camera", mounted)
        for path, camera in cameras.values():
            add_camera(stage, path, camera)

    SimulationManager.setup_simulation(dt=PHYSICS_DT, device="cpu")
    SimulationManager.enable_fabric(False)          # link poses go to USD, where the renderer and the cameras read them
    settings = carb.settings.get_settings()
    settings.set_bool("/app/player/playSimulations", True)      # physics must initialise on play ...
    app_utils.play(commit=True)
    settings.set_bool("/app/player/playSimulations", False)     # ... but only explicit steps advance it
    robot, driven = sim_station.articulation(reference.joints)
    names = list(robot.dof_names)
    flanges = RigidPrim([str(sim_station.link_prim(stage, f"{arm}_gripper").GetPath()) for arm in ARMS])

    start = np.zeros(len(names), np.float32)
    start[driven] = reference.position[0]
    for arm in ARMS:
        start[names.index(f"{arm}_joint8")] = start[names.index(f"{arm}_joint7")]
    robot.set_dof_positions(start)
    robot.set_dof_velocities(np.zeros_like(start))

    renderer = None if args.no_render else Renderer(cameras, HEAD)
    videos = {} if args.no_render else {name: Video(args.out / f"{name}.mp4", episode.meta["fps"], camera.width, camera.height)
                                        for name, (_, camera) in cameras.items()}
    masks = []
    q = np.zeros((n_steps + 1, len(names)))
    tcp = np.zeros((n_steps + 1, len(ARMS), 4, 4))
    q[0], tcp[0] = start, poses(flanges) @ FLANGE_T_TCP
    frame = 0
    started = time.time()
    for step in range(1, n_steps + 1):
        robot.set_dof_position_targets(reference.position[step].astype(np.float32), dof_indices=driven)
        robot.set_dof_velocity_targets(reference.velocity[step].astype(np.float32), dof_indices=driven)
        SimulationManager.step(steps=1)
        q[step] = robot.get_dof_positions().numpy()[0]
        tcp[step] = poses(flanges) @ FLANGE_T_TCP
        if step == reference.frame_step[frame]:
            if renderer is not None:
                images, mask = renderer.capture()
                for name, image in images.items():
                    videos[name].write(image)
                masks.append(mask)
            frame += 1
    seconds = time.time() - started
    for video in videos.values():
        video.close()
    if masks:
        np.savez_compressed(args.out / "head_mask.npz", shape=np.array(masks[0].shape),
                            masks=np.packbits(np.array(masks).reshape(len(masks), -1), axis=1))

    np.savez_compressed(
        args.out / "replay.npz", dt=PHYSICS_DT, time=np.arange(n_steps + 1) * PHYSICS_DT, frame_step=reference.frame_step[:n_frames],
        dof_names=np.array(names), q=q, joints=np.array(reference.joints), q_target=reference.position[:n_steps + 1],
        arms=np.array(ARMS), tcp=tcp, blocked=reference.blocked[:n_frames], right_base_offset=station.right_base_offset,
        table_z=scene.table_z)
    report = dict(episode=episode.meta["uid"], frames=n_frames, physics_steps=n_steps, simulated_s=round(n_steps * PHYSICS_DT, 2),
                  wall_s=round(seconds, 1), rendered=not args.no_render, **tracking(args.out / "replay.npz", episode, station))
    (args.out / "tracking.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception:      # Kit would otherwise swallow the error and exit 0
        traceback.print_exc()
        os._exit(1)
    app.close()
