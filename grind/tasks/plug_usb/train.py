"""Train the plug_usb teacher policy (PPO on privileged state) in many parallel copies of the scene.

    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.train runs/live/scenes/plug_usb/scene.json --num-envs 2048 \
        --demo runs/live/scenes/plug_usb/replay/states.npz --out runs/live/policies/plug_usb/teacher

The teacher sees the simulator's state (joints, hub, plug, task progress).  Episodes start either at the
recorded start (with the hub's pose randomised) or at a state of the ground-truth replay (`--demo`), so the
policy meets every phase of the task from the first iteration.  The vision student is distilled from it
(`grind.tasks.plug_usb.distill`).

`--prior` also makes the replay an action prior (APEX): its joint targets pull the policy's for the first
`--prior-hold` iterations, then less and less over `--prior-decay` iterations, after which the policy acts alone.
"""
from __future__ import annotations

import argparse
from pathlib import Path


TEACHER_HIDDEN = [512, 256, 128]


def agent_cfg(out: Path, iterations: int, steps: int):
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

    @configclass
    class TeacherCfg(RslRlOnPolicyRunnerCfg):
        num_steps_per_env = steps
        max_iterations = iterations
        save_interval = 50
        experiment_name = "plug_usb_teacher"
        empirical_normalization = False
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        clip_actions = 1.0
        actor = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True,
                                 distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5))
        critic = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True)
        algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                         entropy_coef=0.002, num_learning_epochs=5, num_mini_batches=8,
                                         learning_rate=3e-4, schedule="adaptive", gamma=0.99, lam=0.95,
                                         desired_kl=0.01, max_grad_norm=1.0)

    return TeacherCfg()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--demo", type=Path, help="states.npz written by grind.tasks.plug_usb.replay")
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=32, help="env steps per env per PPO iteration")
    ap.add_argument("--resume", type=Path, help="checkpoint to continue from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior", action="store_true", help="use the --demo replay as an action prior (APEX)")
    ap.add_argument("--prior-hold", type=int, default=200, help="iterations at full prior weight")
    ap.add_argument("--prior-decay", type=int, default=800, help="iterations of decay to no prior")
    ap.add_argument("--episode-s", type=float, help="episode length (env default if not given)")
    args = ap.parse_args()

    import warp as wp
    wp.config.enable_backward = False
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from .env import PlugUsbEnv, make_cfg

    torch.manual_seed(args.seed)
    cfg = make_cfg(str(args.scene), num_envs=args.num_envs, demo_path=str(args.demo) if args.demo else None)
    cfg.seed = args.seed
    if args.prior:
        assert args.demo, "--prior needs --demo"
        cfg.prior_path = str(args.demo)
        cfg.prior_hold, cfg.prior_decay = args.prior_hold * args.steps, args.prior_decay * args.steps
    if args.episode_s:
        cfg.episode_length_s = args.episode_s
    if args.prior:              # episodes run to the replay's end (+5 s) wherever they start, so from the start: ~95 s
        cfg.end_tail = 150
        cfg.episode_length_s = max(cfg.episode_length_s, 100.0)
    env = RslRlVecEnvWrapper(PlugUsbEnv(cfg), clip_actions=1.0)
    agent = agent_cfg(args.out, args.iterations, args.steps)
    agent.seed = args.seed
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    args.out.mkdir(parents=True, exist_ok=True)
    runner = create_rsl_rl_runner(env, agent, log_dir=str(args.out))
    if args.resume:
        runner.load(str(args.resume))
        env.unwrapped.prior_step0 = runner.current_learning_iteration * args.steps
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
