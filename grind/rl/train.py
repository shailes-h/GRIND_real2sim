"""Train a task's teacher policy (PPO on privileged state) in many parallel copies of its scene.

    $GRIND_LAB_PYTHON -m grind.rl.train plug_usb runs/live/scenes/plug_usb/scene.json --num-envs 16384 --steps 24 \
        --demo runs/live/scenes/plug_usb/replay/states.npz --prior --drill 0.5 --dr-start 0.4 --end-on-success \
        --out runs/live/policies/plug_usb/teacher

The teacher sees the simulator's state (robot, task objects, task progress).  Episodes start either at the
recorded start or, with `--demo` (states.npz of a successful ground-truth replay), as drills at replay states the
start curriculum picks (`--drill` of them), so the policy meets every phase of the task from the first
iteration and practises where it fails.

`--prior` also makes the replay an action prior (APEX): its joint targets pull the policy's for the first
`--prior-hold` iterations, then less and less over `--prior-decay` iterations, after which the policy acts alone.
`--dr-start` widens the workpiece's randomised pose from that share of its full range as the policy copes.
Both curricula are saved beside every checkpoint (`model_N.curriculum.json`) and continue on `--resume`.

`--stop-at R` ends training once the task succeeds from the recorded start at rate R (running mean over finished
episodes) with the prior gone and the randomisation at full range, for `--stop-patience` iterations: the teacher
is done.  `train_summary.json` in `--out` records why it stopped and how long it took.  To end a run early and
cleanly (checkpoint, summary), create the file `<out>/STOP`.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

TEACHER_HIDDEN = [512, 256, 128]
GAMMA = 0.99


def agent_cfg(out: Path, iterations: int, steps: int, init_std: float = 0.2):
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg

    @configclass
    class TeacherCfg(RslRlOnPolicyRunnerCfg):
        num_steps_per_env = steps
        max_iterations = iterations
        save_interval = 50
        experiment_name = "teacher"
        empirical_normalization = False
        obs_groups = {"actor": ["policy"], "critic": ["policy"]}
        clip_actions = 1.0
        # exploration noise: 0.2 lets the untrained policy keep a grasp under the full prior; fine insertion
        # (plug_usb: ~0.6 mm play) wants 0.05 (`--init-std`)
        actor = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True,
                                 distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=init_std))
        critic = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True)
        algorithm = RslRlPpoAlgorithmCfg(value_loss_coef=1.0, use_clipped_value_loss=True, clip_param=0.2,
                                         entropy_coef=0.002, num_learning_epochs=5, num_mini_batches=8,
                                         learning_rate=3e-4, schedule="adaptive", gamma=GAMMA, lam=0.95,
                                         desired_kl=0.01, max_grad_norm=1.0)

    return TeacherCfg()


def widen(checkpoint: Path, out: Path, one_step: int, history: int) -> bool:
    """Give a checkpoint trained without history the inputs of `history` (see `grind.rl.env.observation_size`):
    the new inputs start with zero weight, so policy and value are unchanged; their normalisers copy the present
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


class Finished(Exception):
    pass


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task", help="grind.tasks.<task>")
    ap.add_argument("scene", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--demo", type=Path, help="states.npz of a successful ground-truth replay")
    ap.add_argument("--iterations", type=int, default=1500)
    ap.add_argument("--steps", type=int, default=24, help="env steps per env per PPO iteration")
    ap.add_argument("--resume", type=Path, help="checkpoint to continue from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prior", action="store_true", help="use the --demo replay as an action prior (APEX)")
    ap.add_argument("--prior-hold", type=int, default=200, help="iterations at full prior weight")
    ap.add_argument("--prior-decay", type=int, default=800, help="iterations of decay to no prior")
    ap.add_argument("--episode-s", type=float, help="episode length (env default if not given)")
    ap.add_argument("--drill", type=float, default=0.0,
                    help="share of episodes that are drills: start at replay states the start curriculum picks (with --demo)")
    ap.add_argument("--drill-noise", type=float, default=0.01, help="rad, std of the drills' arm target jolt")
    ap.add_argument("--init-std", type=float,
                    help="exploration noise of the arm actions (default 0.2); with --resume it replaces the checkpoint's")
    ap.add_argument("--history", type=int, default=3, help="past observations and actions the policy sees")
    ap.add_argument("--gripper-std", type=float,
                    help="exploration noise of the two gripper actions (also on --resume): opening both takes big steps")
    ap.add_argument("--dr-start", type=float,
                    help="widen the workpiece's randomised pose from this share of its full range (default: full range)")
    ap.add_argument("--end-on-success", action="store_true",
                    help="end episodes at success, paying what holding it would have earned (saves the held seconds)")
    ap.add_argument("--stop-at", type=float, help="stop once the task succeeds this often from its start (see above)")
    ap.add_argument("--stop-patience", type=int, default=20, help="iterations the --stop-at rate must hold")
    ap.add_argument("--max-hours", type=float,
                    help="time budget: end after this many hours of training, saving the checkpoint and summary")
    args = ap.parse_args()
    t0 = time.time()

    import warp as wp
    wp.config.enable_backward = False
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from .env import observation_size, replay_episodes
    from .task import load
    task = load(args.task)

    torch.manual_seed(args.seed)
    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs)
    cfg.seed = args.seed
    cfg.history = args.history
    cfg.observation_space = observation_size(task.OBSERVATIONS, args.history)
    if args.prior:
        assert args.demo, "--prior needs --demo"
        cfg.prior_path = str(args.demo)
        cfg.prior_hold, cfg.prior_decay = args.prior_hold * args.steps, args.prior_decay * args.steps
    if args.episode_s:
        cfg.episode_length_s = args.episode_s
    if args.demo:
        replay_episodes(cfg, str(args.demo))
        cfg.drill_fraction, cfg.drill_noise = args.drill, args.drill_noise
    if args.dr_start is not None:
        cfg.dr_scale, cfg.dr_ramp = args.dr_start, True
    if args.end_on_success:
        cfg.terminate_on_success, cfg.success_value = True, 0.1 * task.SUCCESS_LEVEL / (1 - GAMMA)
    env = RslRlVecEnvWrapper(task.ENV(cfg), clip_actions=1.0)
    agent = agent_cfg(args.out, args.iterations, args.steps, 0.2 if args.init_std is None else args.init_std)
    agent.experiment_name = f"{args.task}_teacher"
    agent.seed = args.seed
    agent = handle_deprecated_rsl_rl_cfg(agent, check_rsl_rl_version())
    args.out.mkdir(parents=True, exist_ok=True)
    runner = create_rsl_rl_runner(env, agent, log_dir=str(args.out))
    save = runner.save

    def save_with_curriculum(path, *a, **kw):      # the curricula's state beside every checkpoint
        save(path, *a, **kw)
        Path(path).with_suffix(".curriculum.json").write_text(json.dumps(env.unwrapped.curriculum_state()))

    runner.save = save_with_curriculum
    if args.resume:
        wide = args.out / f"widened_{args.resume.name}"
        if widen(args.resume, wide, task.OBSERVATIONS, args.history):    # more history than it was trained with
            runner.load(str(wide), load_cfg=dict(actor=True, critic=True, iteration=True))
            print(f"resumed {args.resume} with history {args.history} (new inputs start at zero weight)")
        else:
            runner.load(str(args.resume))
        env.unwrapped.prior_step0 = runner.current_learning_iteration * args.steps
        state = args.resume.with_suffix(".curriculum.json")
        if state.exists():
            env.unwrapped.load_curriculum_state(json.loads(state.read_text()))
            print(f"curricula continue from {state}")
    stds = [m for m in runner.alg.actor.modules() if hasattr(m, "std_param")]
    assert len(stds) == 1, "expected one Gaussian std in the actor"
    if args.resume and args.init_std is not None:   # a resumed actor keeps its std unless told otherwise
        stds[0].std_param.data[:12] = args.init_std
    if args.gripper_std is not None:         # the actor's per-action std: the last two actions are the grippers
        stds[0].std_param.data[12:] = args.gripper_std

    first_it = runner.current_learning_iteration
    summary = dict(task=args.task, args={k: str(v) for k, v in vars(args).items()}, first_iteration=first_it,
                   setup_s=round(time.time() - t0, 1))
    log, held = runner.logger.log, [0]

    def log_and_judge(*a, **kw):             # after every iteration: is the teacher done?
        log(*a, **kw)
        u = env.unwrapped
        full = (u.ramp.scale if u.ramp is not None else u.cfg.dr_scale) >= 1.0
        alone = u.prior is None or u.beta == 0.0
        ok = args.stop_at is not None and full and alone and not math.isnan(u.task_success) and u.task_success >= args.stop_at
        held[0] = held[0] + 1 if ok else 0
        if held[0] >= args.stop_patience:
            raise Finished(f"task success >= {args.stop_at} for {args.stop_patience} iterations")
        if args.max_hours is not None and time.time() - t1 > args.max_hours * 3600:
            raise Finished(f"time budget of {args.max_hours} h")
        if (args.out / "STOP").exists():
            raise Finished("asked to stop (STOP file)")

    runner.logger.log = log_and_judge
    t1 = time.time()
    try:
        runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
        summary["stopped"] = "iterations"
    except Finished as why:
        runner.save(str(args.out / f"model_{runner.current_learning_iteration}.pt"))
        summary["stopped"] = str(why)
    u = env.unwrapped
    summary.update(last_iteration=runner.current_learning_iteration, train_s=round(time.time() - t1, 1),
                   checkpoint=str(args.out / f"model_{runner.current_learning_iteration}.pt"),
                   task_success=u.task_success, drill_success=u.drill_success,
                   dr_scale=u.ramp.scale if u.ramp is not None else u.cfg.dr_scale, curricula=u.curriculum_state())
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps({k: v for k, v in summary.items() if k != "curricula"}, indent=1))
    env.close()
    app.close()


if __name__ == "__main__":
    main()
