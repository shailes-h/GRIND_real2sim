"""Run a plug_usb vision policy, trained in simulation, on the real robot.

    .venv-lerobot/bin/python -m grind.live.deploy runs/live/policies/plug_usb/student/export \
        --scene runs/live/scenes/plug_usb/scene.json --out runs/live/deploy [--dry-run]

Before: the follower servers are running, the scene is reset (the plug in the hub's end port, the hub where the
recording started it), and someone is at the e-stop.  The arms first move (slowly, planned and checked) to the
policy's start pose; then the policy runs at 30 Hz for at most `--seconds`.  It sees what it saw in simulation:
the three cameras scaled to 128 x 96, joint angles and velocities, its last targets and the time.  Its actions
change the joint targets by at most `action_scale` per step and the gripper openings by at most `gripper_step`
(policy.json; older policies without it set the openings directly).

Every target is checked before it is sent (`grind.live.robot`: joint limits, links above the table, the arms
apart, fingertips above the table) and the run stops, holding where it is, if a check fails, an arm lags its
target by more than `MAX_LAG`, or a joint torque passes `MAX_TORQUE`.  `--dry-run` runs the cameras and the
policy and logs what it would command, without moving anything after the start pose.  Everything is logged to
--out/<time>/ (images at 4 Hz, states, targets, torques) for the next round of simulation updates.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .robot import Rig, Unsafe

RATE = 30.0                    # Hz, the policy's rate in simulation
MAX_LAG = 0.25                 # rad, target - position before the run stops
MAX_TORQUE = np.array([20.0, 26.0, 26.0, 8.0, 8.0, 8.0])     # N m, per joint
FINGERTIP_FLOOR = 0.004        # m above the table the fingertips may go


class LatestFrame:
    """A colour-only RealSense stream read on its own thread; `frame()` is the newest image (no waiting)."""

    def __init__(self, serial: str):
        import threading

        import pyrealsense2 as rs
        config = rs.config()
        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.rgb8, 30)
        self.pipe = rs.pipeline()
        self.pipe.start(config)
        for _ in range(30):
            self.pipe.wait_for_frames()
        self.latest, self.running = None, True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()
        while self.latest is None:
            time.sleep(0.005)

    def _run(self):
        while self.running:
            f = self.pipe.wait_for_frames()
            self.latest = np.asanyarray(f.get_color_frame().get_data()).copy()

    def frame(self) -> np.ndarray:
        return self.latest

    def close(self):
        self.running = False
        self.thread.join(timeout=1.0)
        self.pipe.stop()


def load_policy(export: Path):
    import torch
    spec = json.loads((export / "policy.json").read_text())
    policy = torch.jit.load(str(export / "student_jit.pt"), map_location="cpu")   # a few ms per step; this venv's
    # torch has no kernels for the RTX 5090
    policy.eval()
    return policy, spec


def image(rgb: np.ndarray, size: tuple[int, int]):
    from PIL import Image
    import torch
    small = np.asarray(Image.fromarray(rgb).resize(size, Image.BOX), np.float32) / 255.0
    return torch.from_numpy(small).permute(2, 0, 1)[None]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("export", type=Path, help="folder with student_jit.pt and policy.json (grind.tasks.plug_usb.distill)")
    ap.add_argument("--scene", type=Path, default=Path("runs/live/scenes/plug_usb/scene.json"))
    ap.add_argument("--rig", type=Path, default=Path("runs/live/rig/rig.json"))
    ap.add_argument("--out", type=Path, default=Path("runs/live/deploy"))
    ap.add_argument("--seconds", type=float, default=None, help="default: the training episode length")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    import torch
    policy, spec = load_policy(args.export)
    device = torch.device("cpu")
    scene = json.loads(args.scene.read_text())
    rig_info = json.loads(args.rig.read_text())
    rig = Rig(table_z=scene["table_z"])
    serial = {arm["side"]: arm["wrist_camera"] for arm in rig_info["arms"].values()}
    cameras = {"top": LatestFrame(rig_info["top_camera"]), "left_wrist": LatestFrame(serial["left"]),
               "right_wrist": LatestFrame(serial["right"])}
    size = (spec["image_width"], spec["image_height"])
    seconds = args.seconds or spec["episode_s"]
    out = args.out / time.strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    log = dict(spec=spec, dry_run=args.dry_run, steps=[])
    start = np.asarray(scene["robot"]["start_state"], float)
    try:
        # to the start pose, one arm at a time, planned and checked
        for a, arm in enumerate(("left", "right")):
            rig.move(arm, start[7 * a:7 * a + 7], None)
        targets = np.concatenate([start[0:6], start[7:13], [start[6], start[13]]])     # policy layout
        history = spec.get("history", 0)        # past steps and actions, newest first (as in sim training)
        past, past_actions = None, [np.zeros(14, np.float32)] * history
        t0 = time.monotonic()
        for k in range(int(seconds * RATE)):
            obs = {arm: rig.obs(arm) for arm in ("left", "right")}
            state = np.concatenate([np.r_[obs[arm]["joint_pos"][:6], obs[arm]["gripper_pos"]] for arm in ("left", "right")])
            q = np.concatenate([state[0:6], state[7:13], [state[6], state[13]]])
            dq = np.concatenate([obs["left"]["joint_vel"][:6], obs["right"]["joint_vel"][:6],
                                 obs["left"]["gripper_vel"], obs["right"]["gripper_vel"]])
            now = np.concatenate([q, 0.1 * dq, targets, [k / RATE / spec["episode_s"]]]).astype(np.float32)
            past = [now] * history if past is None else past          # the first step fills the history
            proprio = np.concatenate([now, *past, *past_actions]).astype(np.float32)
            frames = {name: cam.frame() for name, cam in cameras.items()}
            images = [image(frames[name], size).to(device) for name in spec["cameras"]]
            with torch.no_grad():
                action = policy(torch.from_numpy(proprio)[None].to(device), images)[0].clamp(-1, 1).cpu().numpy()
            if history:
                past, past_actions = [now] + past[:-1], [action.astype(np.float32)] + past_actions[:-1]
            new = targets.copy()
            new[:12] += spec["action_scale"] * action[:12]
            new[12:] = np.clip(targets[12:] + spec["gripper_step"] * action[12:], 0.0, 1.0) if "gripper_step" in spec \
                else 0.5 * (action[12:] + 1.0)
            command = np.concatenate([new[0:6], [new[12]], new[6:12], [new[13]]])           # robot layout
            for a, arm in enumerate(("left", "right")):
                rig.check(arm, command[None], None)
            tips = rig.station.tcp_poses(command[None])
            if min(tips[arm][0, 2, 3] for arm in ("left", "right")) < scene["table_z"] + FINGERTIP_FLOOR:
                raise Unsafe("a fingertip target is at the table")
            lag = max(np.abs(targets[:12] - q[:12]).max(), 0.0)
            torque = np.concatenate([np.abs(obs["left"]["joint_eff"][:6]), np.abs(obs["right"]["joint_eff"][:6])])
            if lag > MAX_LAG or np.any(torque > np.tile(MAX_TORQUE, 2)):
                raise Unsafe(f"step {k}: lag {lag:.3f} rad, torque {np.round(torque, 1)}")
            if not args.dry_run:
                for a, arm in enumerate(("left", "right")):
                    rig.clients[arm].command_joint_pos(command[7 * a:7 * a + 7])
                targets = new
            entry = dict(t=time.monotonic() - t0, state=state.tolist(), action=action.tolist(), command=command.tolist(),
                         effort=torque.tolist())
            log["steps"].append(entry)
            if k % int(RATE / 4) == 0:
                np.savez_compressed(out / f"frame_{k:05d}.npz", **frames)
            time.sleep(max(0.0, t0 + (k + 1) / RATE - time.monotonic()))
        print(f"policy ran {seconds:.0f} s")
    except (Unsafe, KeyboardInterrupt) as e:
        here = rig.state()
        for a, arm in enumerate(("left", "right")):        # hold where the arms are
            rig.clients[arm].command_joint_pos(here[7 * a:7 * a + 7])
        log["stopped"] = str(e) or "interrupted"
        print(f"stopped: {log['stopped']}")
    finally:
        for cam in cameras.values():
            cam.close()
        (out / "run.json").write_text(json.dumps(log))
        print(f"log: {out}")


if __name__ == "__main__":
    main()
