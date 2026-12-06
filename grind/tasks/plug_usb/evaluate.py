"""Success rate of a plug_usb policy in simulation, from the recorded start (hub pose randomised as in training).

    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.evaluate runs/live/scenes/plug_usb/scene.json \
        --teacher runs/live/policies/plug_usb/teacher/model_1999.pt --demo runs/live/scenes/plug_usb/replay/states.npz
    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.evaluate runs/live/scenes/plug_usb/scene.json \
        --student runs/live/policies/plug_usb/student/export [--num-envs 64]
    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.evaluate runs/live/scenes/plug_usb/scene.json \
        --expert runs/live/scenes/plug_usb/replay/replay.json

Runs one episode in every copy (deterministic actions) and reports the share that reach success (plug seated in a
port after having been out, both grippers open), how many got the plug out, and when.

The insertion skill alone: start just after the replay's pull, with or without the action prior, e.g.

    ... --teacher model_500.pt --demo runs/live/scenes/plug_usb/replay/states.npz --start-s 38 55 --prior-weight 1
    ... --zero --demo runs/live/scenes/plug_usb/replay/states.npz --start-s 38 55 --prior-weight 1   # the prior alone
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    who = ap.add_mutually_exclusive_group(required=True)
    who.add_argument("--zero", action="store_true", help="zero actions: with --prior-weight, the prior alone")
    who.add_argument("--teacher", type=Path, help="PPO checkpoint (grind.tasks.plug_usb.train)")
    who.add_argument("--student", type=Path, help="export folder (grind.tasks.plug_usb.distill)")
    who.add_argument("--expert", type=Path, help="replay.json of the ground truth: the scripted expert (expert.Plugger)")
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--no-randomise", action="store_true", help="the hub exactly where the recording started it")
    ap.add_argument("--out", type=Path, help="write the result here (json)")
    ap.add_argument("--demo", type=Path, help="states.npz the policy was trained with: episodes on its clock (~95 s)")
    ap.add_argument("--start-s", type=float, nargs=2, metavar=("FROM", "TO"),
                    help="start at replay states between these times (with --demo), e.g. 38 55: just after the pull")
    ap.add_argument("--prior-weight", type=float, default=0.0, help="action prior weight during the episode (with --demo)")
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=args.student is not None).app

    import torch

    from .env import PlugUsbEnv, make_cfg, replay_episodes

    cfg = make_cfg(str(args.scene), num_envs=args.num_envs, cameras=args.student is not None)
    if args.demo:
        replay_episodes(cfg, str(args.demo), demo_fraction=0.0)       # every episode from the recorded start
    if args.no_randomise:
        cfg.hub_xy_noise = cfg.hub_yaw_noise = 0.0
    if args.demo and args.prior_weight > 0:
        cfg.prior_path = str(args.demo)
    env = PlugUsbEnv(cfg)
    if args.prior_weight > 0:
        env.prior_weight = lambda: args.prior_weight
    plugger = None
    if args.zero:
        policy = lambda obs: torch.zeros(env.num_envs, 14, device=env.device)
    elif args.teacher:
        policy = teacher_policy(args.teacher, env)
    elif args.expert:
        from .expert import Plugger
        plugger = Plugger(env, json.loads(args.expert.read_text()))
        policy = lambda obs: plugger.act()
    else:
        spec = json.loads((args.student / "policy.json").read_text())
        net = torch.jit.load(str(args.student / "student_jit.pt"), map_location=env.device)
        policy = lambda obs: net(obs["proprio"], [obs[c] for c in spec["cameras"]])
    obs, _ = env.reset()
    n = env.num_envs
    if args.start_s:
        k = torch.randint(int(args.start_s[0] * 30), int(args.start_s[1] * 30), (n,), device=env.device)
        env.restore({key: v[k] for key, v in env.demo.items()})
        env.ref_k[:], env.hub_offset[:] = k, 0.0
        obs = env._get_observations()
        if plugger is not None:
            plugger.reset(torch.ones(n, dtype=torch.bool, device=env.device))
    out_t = torch.full((n,), float("nan"), device=env.device)
    success_t = torch.full((n,), float("nan"), device=env.device)
    done = torch.zeros(n, dtype=torch.bool, device=env.device)
    for k in range(int(env.max_episode_length)):
        with torch.no_grad():
            action = policy(obs)
        obs, _, terminated, truncated, _ = env.step(action)
        if plugger is not None:
            plugger.reset(terminated | truncated)
            if k % 60 == 0:
                print(f"t {k / 30:4.1f}s phases {torch.bincount(plugger.phase, minlength=6).tolist()}", flush=True)
        t = (k + 1) / 30.0
        out_t = torch.where(torch.isnan(out_t) & env.was_out & ~done, torch.full_like(out_t, t), out_t)
        success_t = torch.where(torch.isnan(success_t) & env.success & ~done, torch.full_like(success_t, t), success_t)
        done |= terminated | truncated
    result = dict(start_s=args.start_s, prior_weight=args.prior_weight, envs=n, success=float((~torch.isnan(success_t)).float().mean()), plug_out=float((~torch.isnan(out_t)).float().mean()),
                  median_success_s=float(success_t[~torch.isnan(success_t)].median()) if (~torch.isnan(success_t)).any() else None,
                  policy=str(args.teacher or args.student or args.expert or "zero"), randomised=not args.no_randomise)
    print(json.dumps(result, indent=1))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1))
    app.close()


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
