"""Success rate of a task's policy in simulation, from the recorded start, the workpiece's pose randomised over
its full range (as training reaches it).

    $GRIND_LAB_PYTHON -m grind.rl.evaluate plug_usb runs/live/scenes/plug_usb/scene.json \
        --teacher runs/live/policies/plug_usb/teacher/model_1999.pt --demo runs/live/scenes/plug_usb/replay/states.npz
    $GRIND_LAB_PYTHON -m grind.rl.evaluate plug_usb runs/live/scenes/plug_usb/scene.json \
        --student runs/live/policies/plug_usb/student/export [--num-envs 64]

Runs one episode in every copy (deterministic actions) and reports the share that succeed by the task's rule, when,
and when each of the task's milestones (`TaskEnv.task_milestones`) was first reached.

A part of the task alone: start at replay states, with or without the action prior, e.g.

    ... --teacher model_500.pt --demo states.npz --start-s 38 55 --prior-weight 1
    ... --zero --demo states.npz --start-s 38 55 --prior-weight 1      # the prior alone
    ... --teacher model_500.pt --demo states.npz --drill 56.4 60       # drills: arm targets jolted, no prior
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", help="grind.tasks.<task>")
    ap.add_argument("scene", type=Path)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--zero", action="store_true", help="zero actions: with --prior-weight, the prior alone")
    who.add_argument("--teacher", type=Path, help="PPO checkpoint (grind.rl.train)")
    who.add_argument("--student", type=Path, help="export folder of a distilled student (policy.json, student_jit.pt)")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--no-randomise", action="store_true", help="the workpiece exactly where the recording started it")
    ap.add_argument("--hub-scale", "--dr-scale", dest="dr_scale", type=float, default=1.0,
                    help="share of the workpiece's full randomised range used; 1 is what training reaches")
    ap.add_argument("--out", type=Path, help="write the result here (json)")
    ap.add_argument("--demo", type=Path, help="states.npz the policy was trained with: episodes on its clock")
    ap.add_argument("--start-s", type=float, nargs=2, metavar=("FROM", "TO"),
                    help="start at replay states between these times (with --demo), e.g. 38 55: just after the pull")
    ap.add_argument("--prior-weight", type=float, default=0.0, help="action prior weight during the episode (with --demo)")
    ap.add_argument("--video", type=Path, help="also write an mp4 of the first copies' three cameras (use few --num-envs)")
    ap.add_argument("--video-rows", type=int, default=4, help="copies shown in the video")
    ap.add_argument("--drill", type=float, nargs=2, metavar=("FROM", "TO"),
                    help="drills (with --demo): start in this replay window (s), arm targets jolted, no prior")
    ap.add_argument("--drill-noise", type=float, default=0.01, help="rad, std of the drills' arm target jolt")
    ap.add_argument("--noise", type=float, default=0.0, help="Gaussian action noise (PPO's exploration) added to the policy")
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    cameras = args.student is not None or args.video is not None
    app = AppLauncher(headless=True, enable_cameras=cameras).app

    import torch

    from .env import ACTIONS, FPS, observation_size, replay_episodes
    from .task import load
    task = load(args.task)

    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs, cameras=cameras,
                        **({} if args.student is not None or args.video is None else dict(image_scale=0.5)))
    if args.demo:
        replay_episodes(cfg, str(args.demo), demo_fraction=0.0)       # every episode from the recorded start
    if args.teacher:                           # the history the checkpoint was trained with, from its input width
        width = torch.load(args.teacher, map_location="cpu", weights_only=False)["actor_state_dict"]["mlp.0.weight"].shape[1]
        cfg.history = (width - task.OBSERVATIONS) // (task.OBSERVATIONS + ACTIONS)
        cfg.observation_space = width
    elif args.student:
        cfg.history = json.loads((args.student / "policy.json").read_text()).get("history", 0)
        cfg.observation_space = observation_size(task.OBSERVATIONS, cfg.history)
    if args.demo and args.drill:
        cfg.drill_fraction, cfg.drill_window_s, cfg.drill_noise = 1.0, tuple(args.drill), args.drill_noise
    cfg.dr_scale = args.dr_scale
    if args.no_randomise:
        cfg.workpiece_xy_noise = cfg.workpiece_yaw_noise = 0.0
    if args.demo and args.prior_weight > 0:
        cfg.prior_path = str(args.demo)
    env = task.ENV(cfg)
    if args.prior_weight > 0:
        env.prior_weight = lambda: args.prior_weight
    if args.zero:
        policy = lambda obs: torch.zeros(env.num_envs, ACTIONS, device=env.device)
    elif args.teacher:
        policy = teacher_policy(args.teacher, env)
    else:
        spec = json.loads((args.student / "policy.json").read_text())
        net = torch.jit.load(str(args.student / "student_jit.pt"), map_location=env.device)
        policy = lambda obs: net(obs["proprio"], [obs[c] for c in spec["cameras"]])
    obs, _ = env.reset()
    n = env.num_envs
    if args.start_s:
        k = torch.randint(int(args.start_s[0] * FPS), int(args.start_s[1] * FPS), (n,), device=env.device)
        env.restore({key: v[k] for key, v in env.demo.items()})
        env.ref_k[:], env.dr[:] = k, 0.0
        obs = env._get_observations()
    start_dr = env.dr[:, :3].clone()           # each copy's workpiece shift (x, y m; yaw rad) for its one episode
    nan = lambda: torch.full((n,), float("nan"), device=env.device)
    success_t, reached = nan(), {}
    done = torch.zeros(n, dtype=torch.bool, device=env.device)
    video = Video(args.video, env, min(args.video_rows, n)) if args.video else None
    for k in range(int(env.max_episode_length)):
        with torch.no_grad():
            action = policy(obs)
        if args.noise > 0:
            action = action + args.noise * torch.randn_like(action)
        obs, _, terminated, truncated, _ = env.step(action)
        if video is not None and k % 3 == 0:
            video.add(k, done | terminated | truncated)
        t = (k + 1) / FPS
        for name, hit in env.task_milestones().items():
            first = reached.setdefault(name, nan())
            reached[name] = torch.where(torch.isnan(first) & hit & ~done, torch.full_like(first, t), first)
        success_t = torch.where(torch.isnan(success_t) & env.success & ~done, torch.full_like(success_t, t), success_t)
        done |= terminated | truncated
        if (done | ~torch.isnan(success_t)).all():     # every copy has ended or succeeded: nothing left to measure
            break
    ok = ~torch.isnan(success_t)
    result = dict(task=args.task, policy=str(args.teacher or args.student or "zero"), envs=n,
                  success=float(ok.float().mean()),
                  median_success_s=float(success_t[ok].median()) if ok.any() else None,
                  milestones={name: float((~torch.isnan(v)).float().mean()) for name, v in reached.items()},
                  dr_scale=0.0 if args.no_randomise else args.dr_scale, start_s=args.start_s,
                  prior_weight=args.prior_weight, noise=args.noise, drill=args.drill,
                  drill_noise=args.drill_noise if args.drill else None,
                  per_env=[dict(dr=[round(float(x), 4) for x in start_dr[i]],
                                success_s=None if torch.isnan(success_t[i]) else round(float(success_t[i]), 2),
                                **{name: None if torch.isnan(v[i]) else round(float(v[i]), 2) for name, v in reached.items()})
                           for i in range(n)])
    if video is not None:
        video.close()
    print(json.dumps({k: v for k, v in result.items() if k != "per_env"}, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    app.close()


class Video:
    """The first `rows` copies, one row each: top, left wrist and right wrist camera, with time and task state."""

    def __init__(self, path: Path, env, rows: int):
        import subprocess
        self.env, self.rows = env, rows
        cam = env.scene["top_camera"].cfg
        path.parent.mkdir(parents=True, exist_ok=True)
        self.ffmpeg = subprocess.Popen(          # raw RGB frames in, H.264 out
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{3 * cam.width}x{rows * cam.height}",
             "-r", "10", "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "23", str(path)], stdin=subprocess.PIPE)

    def add(self, k: int, finished):
        import cv2
        import numpy as np
        env = self.env
        labels = env.task_labels()
        rows = []
        for i in range(self.rows):
            tiles = []
            for name in ("top", "left_wrist", "right_wrist"):
                rgb = env.scene[f"{name}_camera"].data.output["rgb"]
                rgb = rgb.torch if hasattr(rgb, "torch") else rgb
                tiles.append(rgb[i, ..., :3].cpu().numpy().astype(np.uint8))
            row = np.ascontiguousarray(np.concatenate(tiles, 1))
            state = "SUCCESS" if bool(env.succeeded[i]) else labels[i]
            text = f"copy {i}  {k / 30:5.1f} s  {state}" + ("  (ended)" if bool(finished[i]) else "")
            cv2.putText(row, text, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
            rows.append(row)
        self.ffmpeg.stdin.write(np.concatenate(rows, 0).tobytes())

    def close(self):
        self.ffmpeg.stdin.close()
        assert self.ffmpeg.wait() == 0, "ffmpeg failed"


def teacher_policy(checkpoint: Path, env):
    """The PPO actor of a checkpoint, deterministic."""
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from .train import agent_cfg
    agent = handle_deprecated_rsl_rl_cfg(agent_cfg(checkpoint.parent, 1, 1), check_rsl_rl_version())
    runner = create_rsl_rl_runner(RslRlVecEnvWrapper(env, clip_actions=1.0), agent, log_dir=None)
    runner.load(str(checkpoint))
    act = runner.get_inference_policy(device=env.device)
    from tensordict import TensorDict
    return lambda obs: act(TensorDict(obs, batch_size=[env.num_envs]))


if __name__ == "__main__":
    main()
