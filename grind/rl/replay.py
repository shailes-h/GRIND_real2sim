"""Replay a task's ground-truth (GT) episode in its simulated scene, in several copies at once.

    $GRIND_LAB_PYTHON -m grind.rl.replay <task> runs/loop/<task>/<id>/scene/scene.json --out .../scene/replay \
        --num-envs 8 --states [--video --video-every 3 --video-scale 0.5]

The arms follow the recorded joint commands (scene.json → trajectory.action) through the real servo gains. Where the
real arm pressed on something, the simulated one presses as hard. GPU physics is not bit-exact, so the copies
differ; the summary counts how many succeed by the task's rule.

A task may hand a part of the episode to a scripted helper: `TaskEnv.replay_helper(k, targets)` returns the targets
for frame k. The default returns the recording unchanged. Use a helper only for what the teleoperator did by eye, and
write the reason in the task's `stages.py`.

Writes `replay.json`:
- `frames`: per frame, copy 0's reward level, success rule, milestones, workpiece pose and gripper openings;
- `summary`: when each milestone and success first came, `envs_succeeded` as "a/b", per-copy outcome.

With `--states` it also writes `states.npz`, every frame's state (`TaskEnv.snapshot`) of the first copy that
succeeded: training's drill states and action prior. With `--video` it writes `images.npz` of that copy's cameras,
for the side-by-side comparison with the real ones.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task")
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=8)
    ap.add_argument("--end", type=float, help="s into the episode to stop at (default: its end)")
    ap.add_argument("--states", action="store_true", help="write states.npz from the first copy that succeeded")
    ap.add_argument("--video", action="store_true", help="also render the three cameras (images.npz, for compare)")
    ap.add_argument("--video-every", type=int, default=6, help="render every n-th recorded frame")
    ap.add_argument("--video-scale", type=float, help="rendered size relative to the real 640 x 480 (default: the student's)")
    ap.add_argument("--physics-dt", type=float)
    ap.add_argument("--set", nargs="*", default=[], metavar="FIELD=VALUE",
                    help="task cfg fields for the replay, e.g. replay_expert_from_s=55 (python literals)")
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=args.video).app

    import numpy as np
    import torch

    from .task import load
    task = load(args.task)
    over = {} if args.physics_dt is None else dict(physics_dt=args.physics_dt)
    if args.video_scale is not None:
        over["image_scale"] = args.video_scale
    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs, cameras=args.video, **over)
    cfg.episode_length_s = 1e6
    cfg.workpiece_xy_noise = cfg.workpiece_yaw_noise = 0.0     # the workpiece where the recording had it
    cfg.terminate_on_success = False
    import ast
    for item in args.set:
        key, value = item.split("=", 1)
        assert hasattr(cfg, key), f"{type(cfg).__name__} has no field {key}"
        setattr(cfg, key, ast.literal_eval(value))
    env = task.ENV(cfg)
    scene = env.scene_info
    action = torch.tensor(scene["trajectory"]["action"], dtype=torch.float32, device=env.device)
    fps = scene["trajectory"]["fps"]
    last = len(action) if args.end is None else int(args.end * fps)
    env.reset()
    env._pre_physics_step = lambda a: setattr(env, "actions", a)     # targets are set directly, not by actions
    zero = torch.zeros(env.num_envs, 14, device=env.device)
    frames, snapshots, images, t0 = [], [], {}, time.time()
    cameras = [c for c in ("top", "left_wrist", "right_wrist") if args.video]
    ever = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    first_hit: dict[str, list] = {}
    for k in range(last):
        target = env.replay_helper(k, action[k].expand(env.num_envs, -1).clone())
        env.set_targets(target)
        env.step(zero)
        s = env.task_state()
        ever |= env.success
        milestones = env.task_milestones()
        for name, hit in milestones.items():
            first_hit.setdefault(name, [None] * env.num_envs)
            for i in hit.nonzero()[:, 0].tolist():
                if first_hit[name][i] is None:
                    first_hit[name][i] = k / fps
        if args.states:
            snapshots.append({key: v.cpu().numpy() for key, v in env.snapshot().items()})
        if cameras and k % args.video_every == 0:
            images.setdefault("frame", []).append(k)
            for c in cameras:
                rgb = env.scene[f"{c}_camera"].data.output["rgb"]
                rgb = rgb.torch if hasattr(rgb, "torch") else rgb
                images.setdefault(c, []).append(rgb[..., :3].cpu().numpy().astype(np.uint8))
        wp, wq = env.workpiece_pose()
        frames.append(dict(t=round(k / fps, 3), level=round(float(env.task_level(s)[0]), 3),
                           success_now=bool(env.task_success_now(s)[0]), success=bool(env.success[0]),
                           milestones={name: bool(v[0]) for name, v in milestones.items()},
                           workpiece=[round(float(x), 5) for x in torch.cat([wp[0], wq[0]])],
                           grippers=[round(float(x), 3) for x in env.gripper_opening()[0]]))
        if k % 150 == 0:
            f = frames[-1]
            print(f"t {f['t']:5.1f}s  level {f['level']:5.2f}  success now {f['success_now']}  {f['milestones']}  "
                  f"grippers {f['grippers']}  copies succeeded {int(ever.sum())}/{env.num_envs}", flush=True)
    keep = int(ever.nonzero()[0, 0]) if ever.any() else 0
    success_s = next((f["t"] for f in frames if f["success"]), None)
    summary = dict(success=bool(ever.any()), success_s=success_s, envs_succeeded=f"{int(ever.sum())}/{env.num_envs}",
                   envs_ending_in_success=f"{int(env.success.sum())}/{env.num_envs}",
                   milestones_s={name: v[keep] for name, v in first_hit.items()}, states_from_env=keep,
                   wall_s=round(time.time() - t0, 1), sim_s=round(last / fps, 2),
                   per_env=[dict(success=bool(ever[i]), **{name: v[i] for name, v in first_hit.items()}) for i in range(env.num_envs)])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "replay.json").write_text(json.dumps(dict(summary=summary, frames=frames)))
    if images:
        np.savez_compressed(args.out / "images.npz", frame=np.asarray(images.pop("frame")),
                            **{c: np.stack([x[keep] for x in v]) for c, v in images.items()})
    if snapshots:
        np.savez_compressed(args.out / "states.npz", **{key: np.stack([x[key][keep] for x in snapshots]) for key in snapshots[0]})
    print(json.dumps({k: v for k, v in summary.items() if k != "per_env"}, indent=1))
    app.close()


if __name__ == "__main__":
    main()
