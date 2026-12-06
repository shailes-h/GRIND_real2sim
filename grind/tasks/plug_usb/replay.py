"""Replay the ground-truth teleop episode in the plug_usb simulation and report the task state over time.

    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.replay runs/live/scenes/plug_usb/scene.json --out runs/live/scenes/plug_usb/replay

Arm joints and grippers follow the recorded commands through the real servo gains (gravity is compensated on the
real arms and off on the simulated links), so where the real arm pressed on something (the left gripper holds
the hub down by pressing on it) the simulated one presses as hard; a gripper closed on an object likewise
squeezes it.  `--arms state` follows the recorded positions instead.  Writes replay.json: per frame the plug's
lateral offset from its nearest port, insertion depth, tilt, whether it is out / seated, the grippers' openings,
the hub pose, and the poses of both flanges and the plug in the hub frame (`in_hub`, rows of xyz + xyzw); and
the summary: when the plug first came out, when it was seated again, whether the episode
ends in success, and per copy how it ended.  With `--states`, also states.npz: every frame's full simulator
state (`PlugUsbEnv.snapshot`) of a copy that succeeded, the reset states of training.

The teleoperator re-inserted the plug by searching around the real hub for ~20 s; in simulation the hub is a few
millimetres to centimetres from where it really was, so that search misses.  `--expert-from 55` hands the right
arm to the scripted inserter (`grind.tasks.plug_usb.expert`) from 55 s until the recorded release; the rest is
the recording.  With `--num-envs N` the same replay runs N times side by side (GPU physics is not bit-exact), and
the summary counts how many copies succeed.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=1)
    ap.add_argument("--start", type=float, default=0.0, help="s into the episode")
    ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--video", action="store_true", help="also render the three cameras (images.npz, for compare)")
    ap.add_argument("--video-every", type=int, default=6, help="render every n-th recorded frame")
    ap.add_argument("--video-scale", type=float, help="rendered size relative to the real 640 x 480 (default: the student's)")
    ap.add_argument("--states", action="store_true", help="write states.npz for demo-state resets")
    ap.add_argument("--from-states", type=Path, help="start at --start from this states.npz instead of the recorded start")
    ap.add_argument("--finger-kp", type=float)
    ap.add_argument("--finger-force", type=float)
    ap.add_argument("--cable-armature", type=float)
    ap.add_argument("--arms", choices=("state", "action"), default="action",
                    help="arm targets: the recorded commands (default; the same servo then presses as hard as the real "
                         "one did) or the recorded positions")
    ap.add_argument("--retention", type=float, help="N holding a seated plug in its port (env default if not given)")
    ap.add_argument("--expert-from", type=float,
                    help="s: from then until the recorded release, the right arm is steered by the scripted inserter "
                         "(grind.tasks.plug_usb.expert) instead of following the recording")
    ap.add_argument("--physics-dt", type=float)
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=args.video).app

    import numpy as np
    import torch

    from .env import PlugUsbEnv, make_cfg

    gripper = {k: v for k, v in dict(finger_kp=args.finger_kp, finger_force=args.finger_force, cable_armature=args.cable_armature,
                                                physics_dt=args.physics_dt).items() if v is not None}
    if args.video_scale is not None:
        gripper["image_scale"] = args.video_scale
    cfg = make_cfg(str(args.scene), num_envs=args.num_envs, cameras=args.video, **gripper)
    cfg.episode_length_s = 1e6
    cfg.hub_xy_noise = cfg.hub_yaw_noise = 0.0
    cfg.terminate_on_success = False
    cfg.retention_range = None
    if args.retention is not None:
        cfg.retention_force = args.retention
    env = PlugUsbEnv(cfg)
    scene = env.scene_info
    state = torch.tensor(scene["trajectory"]["state"], dtype=torch.float32, device=env.device)
    action = torch.tensor(scene["trajectory"]["action"], dtype=torch.float32, device=env.device)
    fps = scene["trajectory"]["fps"]
    first = int(args.start * fps)
    last = len(state) if args.end is None else int(args.end * fps)
    env.reset()
    if args.from_states:
        saved = np.load(args.from_states)
        env.restore({k: torch.tensor(saved[k][first], device=env.device).expand(env.num_envs, *saved[k].shape[1:])
                     for k in saved.files})
    elif first > 0:            # start there: put the arms at the recorded pose (the hub stays where it started)
        target = state[first].clone()
        target[6], target[13] = action[first, 6], action[first, 13]
        env.set_targets(target.expand(env.num_envs, -1))
        q = env.robot.data.joint_pos.torch.clone()
        q[:, env.arm_ids] = env.targets[:, :12]
        for a in range(2):
            q[:, env.finger_ids[a]] = (env.targets[:, 12 + a].clamp(0, 1) * env.stroke)[:, None]
        env.robot.write_joint_position_to_sim_index(position=q)
        env.robot.set_joint_position_target_index(target=q)
    zero = torch.zeros(env.num_envs, 14, device=env.device)
    expert, expert_from, shift = None, None, None
    closed = (action[:, 13] < 0.1).nonzero()[:, 0]               # the right gripper holds the plug ...
    release = int(closed[-1]) + 1 if len(closed) else last       # ... until the recording opens it
    if args.expert_from is not None:
        from .expert import Inserter
        expert, expert_from = Inserter(env, scene["hub"]["start_port"]), int(args.expert_from * fps)
    frames, snapshots, images, t0 = [], [], {}, time.time()
    cameras = [c for c in ("top", "left_wrist", "right_wrist") if args.video]
    source = action if args.arms == "action" else state
    for k in range(first, last):
        target = source[k].clone()
        target[6], target[13] = action[k, 6], action[k, 13]
        target = target.expand(env.num_envs, -1).clone()
        if expert is not None and k >= expert_from:
            if k == expert_from:
                expert.start(env.targets[:, 6:12])
            if k < release:
                target[:, 7:13] = expert.step()
            else:                         # after the release: the recording, shifted by where the expert left the arm
                if shift is None:
                    shift = expert.q - source[release, 7:13]
                target[:, 7:13] += shift
        env.set_targets(target)
        env._pre_physics_step = lambda a: setattr(env, "actions", a)     # targets are set directly
        env.step(zero)
        s = env.task_state()
        ever = env.success.clone() if k == first else ever | env.success
        if args.states:
            snapshots.append({k: v.cpu().numpy() for k, v in env.snapshot().items()})
        if cameras and (k - first) % args.video_every == 0:
            images.setdefault("frame", []).append(k)
            for c in cameras:
                rgb = env.scene[f"{c}_camera"].data.output["rgb"]
                rgb = rgb.torch if hasattr(rgb, "torch") else rgb
                images.setdefault(c, []).append(rgb[..., :3].cpu().numpy().astype(np.uint8))      # every copy
        hub = env.hub.data.body_pos_w.torch[0, env.hub_body] - env.scene.env_origins[0]
        frames.append(dict(t=k / fps, lateral_mm=float(s["lateral"][0]) * 1000, depth_mm=float(s["depth"][0]) * 1000,
                           tilt_deg=float(np.degrees(float(s["tilt"][0]))), port=int(s["port"][0]), out=bool(s["out"][0]),
                           seated=bool(s["seated"][0]), success=bool(env.success[0]), grippers=env.gripper_opening()[0].tolist(), hub=hub.tolist(),
                           plug=s["rel"][0].tolist(), tcp=env.tcp()[0].tolist(), grip=env.plug_grip_point()[0].tolist(),
                           in_hub=torch.cat(env.poses_in_hub(), 2)[0].tolist()))     # left flange, right flange, plug
        if k % 150 == 0:
            f = frames[-1]
            if expert is not None and k >= expert_from:
                print(f"expert phase {int(expert.phase[0])}", flush=True)
            print(f"t {f['t']:5.1f}s  port {f['port']} lateral {f['lateral_mm']:6.1f} mm depth {f['depth_mm']:6.1f} mm "
                  f"tilt {f['tilt_deg']:5.1f}  out {f['out']} seated {f['seated']}  grippers {np.round(f['grippers'], 2)}  "
                  f"hub {np.round(f['hub'], 3)}", flush=True)
    out_t = next((f["t"] for f in frames if f["out"]), None)
    reseat_t = next((f["t"] for f in frames if out_t is not None and f["t"] > out_t and f["seated"]), None)
    summary = dict(expert_from_s=args.expert_from, first_out_s=out_t, reseated_s=reseat_t, ends_seated=frames[-1]["seated"], final_port=frames[-1]["port"],
                   success_s=next((f["t"] for f in frames if f["success"]), None), success=bool(env.success[0]),
                   envs_succeeded=f"{int(ever.sum())}/{env.num_envs}", envs_ending_in_success=f"{int(env.success.sum())}/{env.num_envs}",
                   wall_s=time.time() - t0, sim_s=(last - first) / fps,
                   per_env=[dict(success=bool(a), lateral_mm=round(float(b) * 1000, 1), depth_mm=round(float(c) * 1000, 1),
                                 tilt_deg=round(float(np.degrees(float(d))), 1), out=bool(e), grippers=np.round(g.cpu().numpy(), 2).tolist())
                            for a, b, c, d, e, g in zip(ever, s["lateral"], s["depth"], s["tilt"], env.was_out, env.gripper_opening())])
    keep = int(ever.nonzero()[0, 0]) if ever.any() else 0      # states.npz, images.npz: the first copy that succeeded, else 0
    if snapshots or images:
        summary["states_from_env"] = keep
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay.json").write_text(json.dumps(dict(summary=summary, frames=frames)))
    if images:
        np.savez_compressed(args.out / "images.npz", frame=np.asarray(images.pop("frame")),
                            **{k: np.stack([x[keep] for x in v]) for k, v in images.items()})
    if snapshots:
        np.savez_compressed(args.out / "states.npz", **{k: np.stack([x[k][keep] for x in snapshots]) for k in snapshots[0]})
    print(json.dumps(summary, indent=1))
    app.close()


if __name__ == "__main__":
    main()
