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


def agent_cfg(out: Path, iterations: int, steps: int, init_std: float = 0.2):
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
        # exploration noise 0.2: with 0.5 the untrained policy loses the plug under the full prior (out 7 % vs 64 %)
        actor = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True,
                                 distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=init_std))
        critic = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True)
        algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                         entropy_coef=0.002, num_learning_epochs=5, num_mini_batches=8,
                                         learning_rate=3e-4, schedule="adaptive", gamma=0.99, lam=0.95,
                                         desired_kl=0.01, max_grad_norm=1.0)

    return TeacherCfg()


def widen(checkpoint: Path, out: Path, one_step: int, history: int) -> bool:
    """Give a checkpoint trained without history the inputs of `history` (see `env.observation_size`): the new
    inputs start with zero weight, so policy and value are unchanged; their normalisers copy the present
    observation's (actions: mean 0, std 1).  Writes `out`; False if the checkpoint already has these inputs."""
    import torch
    from .env import ACTIONS, observation_size
    c = torch.load(checkpoint, map_location="cpu", weights_only=False)
    old = c["actor_state_dict"]["mlp.0.weight"].shape[1]
    new = observation_size(one_step, history)
    if old == new:
        return False
    assert old == one_step, f"can only widen a checkpoint without history ({old} inputs, expected {one_step})"
    for key in ("actor_state_dict", "critic_state_dict"):
        sd = c[key]
        w = sd["mlp.0.weight"]
        sd["mlp.0.weight"] = torch.cat([w, torch.zeros(w.shape[0], new - old)], 1)
        for stat, blank in (("_mean", 0.0), ("_var", 1.0), ("_std", 1.0)):
            v = sd[f"obs_normalizer.{stat}"]
            sd[f"obs_normalizer.{stat}"] = torch.cat([v.repeat(1, history + 1), torch.full((1, ACTIONS * history), blank)], 1)
    del c["optimizer_state_dict"]
    torch.save(c, out)
    return True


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
    ap.add_argument("--drill", type=float, default=0.0, help="share of episodes that are insertion drills (with --demo)")
    ap.add_argument("--drill-noise", type=float, default=0.01, help="rad, std of the drills' right-arm target jolt")
    ap.add_argument("--init-std", type=float, default=0.2,
                    help="initial exploration noise (actions); the port's ~0.6 mm clearance wants it small")
    ap.add_argument("--history", type=int, default=3, help="past observations and actions the policy sees")
    ap.add_argument("--gripper-std", type=float,
                    help="exploration noise of the two gripper actions (also on --resume): opening both takes big steps")
    args = ap.parse_args()

    import warp as wp
    wp.config.enable_backward = False
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from .env import PlugUsbEnv, make_cfg, replay_episodes

    torch.manual_seed(args.seed)
    cfg = make_cfg(str(args.scene), num_envs=args.num_envs, demo_path=str(args.demo) if args.demo else None)
    cfg.seed = args.seed
    cfg.history = args.history
    from .env import OBSERVATIONS, observation_size
    cfg.observation_space = observation_size(OBSERVATIONS, args.history)
    if args.prior:
        assert args.demo, "--prior needs --demo"
        cfg.prior_path = str(args.demo)
        cfg.prior_hold, cfg.prior_decay = args.prior_hold * args.steps, args.prior_decay * args.steps
    if args.episode_s:
        cfg.episode_length_s = args.episode_s
    if args.demo:
        replay_episodes(cfg, str(args.demo))
        cfg.drill_fraction, cfg.drill_noise = args.drill, args.drill_noise
    env = RslRlVecEnvWrapper(PlugUsbEnv(cfg), clip_actions=1.0)
    agent = agent_cfg(args.out, args.iterations, args.steps, args.init_std)
    agent.seed = args.seed
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    args.out.mkdir(parents=True, exist_ok=True)
    runner = create_rsl_rl_runner(env, agent, log_dir=str(args.out))
    if args.resume:
        wide = args.out / f"widened_{args.resume.name}"
        if widen(args.resume, wide, OBSERVATIONS, args.history):    # more history than it was trained with
            runner.load(str(wide), load_cfg=dict(actor=True, critic=True, iteration=True))
            print(f"resumed {args.resume} with history {args.history} (new inputs start at zero weight)")
        else:
            runner.load(str(args.resume))
        env.unwrapped.prior_step0 = runner.current_learning_iteration * args.steps
    if args.gripper_std is not None:         # the actor's per-action std: the last two actions are the grippers
        stds = [m for m in runner.alg.actor.modules() if hasattr(m, "std_param")]
        assert len(stds) == 1, "expected one Gaussian std in the actor"
        stds[0].std_param.data[12:] = args.gripper_std
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    env.close()
    app.close()


if __name__ == "__main__":
    main()
