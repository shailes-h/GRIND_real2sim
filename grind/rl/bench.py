"""Where a task's simulation time goes, and what a cheaper physics setting costs in fidelity.

    $GRIND_LAB_PYTHON -m grind.rl.bench plug_usb runs/live/scenes/plug_usb/scene.json --demo states.npz \
        --num-envs 4096 [--physics-dt 0.008333] [--iterations 16] [--no-self-collision] [--teacher model.pt --drill 38 60]

Runs `--steps` policy steps (the teacher's actions if given, else small random ones) from drill starts and reports:
  steps_per_s     env steps per second over all copies (the training's sampling rate)
  ms_per_step     wall time of one policy step of all copies, split into the env's phases (actions, physics, dones,
                  rewards, resets, observations), each timed with the GPU synchronised
  gpu_gb          GPU memory in use at the end (all processes: run nothing else)
  drill_success   with --teacher: the share of drills that succeed (fidelity: a cheaper physics that breaks the
                  task shows here)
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
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=4096)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--physics-dt", type=float, help="s per physics step (default the env's, 1/240)")
    ap.add_argument("--iterations", type=int, help="solver position iterations for every articulation")
    ap.add_argument("--no-self-collision", action="store_true", help="the workpiece articulation without self-collisions")
    ap.add_argument("--teacher", type=Path, help="checkpoint whose actions to take (and whose drill success to report)")
    ap.add_argument("--drill", type=float, nargs=2, default=None, metavar=("FROM", "TO"), help="drill window (s)")
    ap.add_argument("--dr-scale", type=float, default=0.0)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import torch

    from .env import ACTIONS, replay_episodes
    from .task import load
    task = load(args.task)
    over = {} if args.physics_dt is None else dict(physics_dt=args.physics_dt)
    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs, **over)
    replay_episodes(cfg, str(args.demo), demo_fraction=1.0)
    cfg.drill_window_s = tuple(args.drill) if args.drill else None
    cfg.dr_scale = args.dr_scale
    if args.iterations:
        cfg.sim.physics.max_position_iteration_count = args.iterations
        for name in ("robot", *task.ENV.TASK_ASSETS):
            spawn = getattr(cfg.scene, name).spawn
            spawn.articulation_props.solver_position_iteration_count = args.iterations
            if getattr(spawn, "rigid_props", None) is not None and spawn.rigid_props.solver_position_iteration_count:
                spawn.rigid_props.solver_position_iteration_count = args.iterations
    if args.no_self_collision:
        getattr(cfg.scene, task.ENV.WORKPIECE).spawn.articulation_props.enabled_self_collisions = False
    if args.teacher:
        width = torch.load(args.teacher, map_location="cpu", weights_only=False)["actor_state_dict"]["mlp.0.weight"].shape[1]
        cfg.history = (width - task.OBSERVATIONS) // (task.OBSERVATIONS + ACTIONS)
        cfg.observation_space = width
    t_build = time.time()
    env = task.ENV(cfg)
    build_s = time.time() - t_build
    timers = {}

    def timed(name, fn):
        def wrapper(*a, **kw):
            torch.cuda.synchronize()
            t = time.perf_counter()
            out = fn(*a, **kw)
            torch.cuda.synchronize()
            timers[name] = timers.get(name, 0.0) + time.perf_counter() - t
            return out
        return wrapper

    for name in ("_pre_physics_step", "_apply_action", "_get_dones", "_get_rewards", "_reset_idx", "_get_observations"):
        setattr(env, name, timed(name, getattr(env, name)))
    env.sim.step = timed("physics", env.sim.step)
    env.scene.update = timed("scene_update", env.scene.update)
    if args.teacher:
        from .evaluate import teacher_policy
        policy = teacher_policy(args.teacher, env)
    else:
        policy = lambda obs: 0.3 * torch.randn(env.num_envs, ACTIONS, device=env.device)
    obs, _ = env.reset()
    won = tried = 0
    judge = env._judge

    def count(env_ids):
        nonlocal won, tried
        ids = env_ids[env.start_k[env_ids] >= 0]
        tried += len(ids)
        won += int(env.succeeded[ids].sum())
        judge(env_ids)

    env._judge = count
    for _ in range(20):                         # warm up
        with torch.no_grad():
            obs, *_ = env.step(policy(obs))
    timers.clear()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(args.steps):
        with torch.no_grad():
            obs, *_ = env.step(policy(obs))
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    result = dict(task=args.task, num_envs=args.num_envs, physics_dt=cfg.sim.dt, decimation=cfg.decimation,
                  iterations=args.iterations, self_collision=not args.no_self_collision, build_s=round(build_s, 1),
                  steps_per_s=round(args.num_envs * args.steps / wall), ms_per_step=round(1000 * wall / args.steps, 1),
                  split_ms={k: round(1000 * v / args.steps, 2) for k, v in sorted(timers.items(), key=lambda kv: -kv[1])},
                  gpu_gb=round((lambda f, t: (t - f) / 1e9)(*torch.cuda.mem_get_info()), 2), episodes=tried,
                  drill_success=round(won / tried, 3) if tried else None, teacher=str(args.teacher) if args.teacher else None,
                  drill=args.drill)
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    app.close()


if __name__ == "__main__":
    main()
