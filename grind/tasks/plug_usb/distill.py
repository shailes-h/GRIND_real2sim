"""Distil the plug_usb teacher into a light vision policy: three 128 x 96 RGB images and proprioception.

    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.distill runs/live/scenes/plug_usb/scene.json \
        --teacher runs/live/policies/plug_usb/teacher/model_1499.pt --num-envs 256 \
        --demo runs/live/scenes/plug_usb/replay/states.npz --out runs/live/policies/plug_usb/student

The student sees only what the real robot has: the top camera and both wrist cameras (rendered at their measured
poses and lenses, colours and brightness randomised per episode, pixel noise per frame), the joint angles and
velocities, its own last joint targets and the time since the start.  It acts in the student's own rollouts and
learns the teacher's action there (DAgger, `rsl_rl` Distillation).  Image encoder (`--encoder`): a frozen
DINOv3 ViT-S/16 with a small trained head per camera (`student.py`, default), or one small CNN per camera.
"""
from __future__ import annotations

import argparse
from pathlib import Path

CAMERAS = ["top", "left_wrist", "right_wrist"]


def agent_cfg(iterations: int, steps: int, encoder: str = "dino"):
    from isaaclab.utils import configclass
    from isaaclab_rl.rsl_rl import (RslRlCNNModelCfg, RslRlDistillationAlgorithmCfg, RslRlDistillationRunnerCfg,
                                    RslRlMLPModelCfg)

    from .train import TEACHER_HIDDEN

    @configclass
    class StudentCfg(RslRlDistillationRunnerCfg):
        num_steps_per_env = steps
        max_iterations = iterations
        save_interval = 25
        experiment_name = "plug_usb_student"
        empirical_normalization = False
        obs_groups = {"student": ["proprio"] + CAMERAS, "teacher": ["policy"]}
        student = RslRlCNNModelCfg(
            cnn_cfg=RslRlCNNModelCfg.CNNCfg(output_channels=[16, 32, 32, 32], kernel_size=[5, 3, 3, 3], stride=[2, 2, 2, 2],
                                            padding="zeros", activation="elu", global_pool="avg"),
            hidden_dims=[256, 128], activation="elu", obs_normalization=True,
            distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=0.1),
            class_name="grind.tasks.plug_usb.student:DinoModel" if encoder == "dino" else "CNNModel")
        teacher = RslRlMLPModelCfg(hidden_dims=TEACHER_HIDDEN, activation="elu", obs_normalization=True,
                                   distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.5))
        algorithm = RslRlDistillationAlgorithmCfg(num_learning_epochs=2, learning_rate=5e-4, gradient_length=steps,
                                                  max_grad_norm=1.0, loss_type="mse")

    return StudentCfg()


def export(runner, env, out: Path):
    """The student as TorchScript (inputs: proprioception (1, P), [top, left wrist, right wrist] images
    (1, 3, H, W) in [0, 1]; output: the action) and policy.json, what `grind.live.deploy` needs to feed it."""
    import json

    import torch

    from .env import GRIPPER_STEP
    out.mkdir(parents=True, exist_ok=True)
    student = runner.alg.get_policy()
    cams = list(student.obs_groups_2d)
    image = env.scene[f"{cams[0]}_camera"].cfg
    jit = student.as_jit().cpu().eval()
    try:
        jit = torch.jit.script(jit)
    except Exception:                        # the DINOv3 backbone (transformers) traces but does not script
        example = (torch.zeros(1, student.obs_dim), [torch.zeros(1, 3, image.height, image.width) for _ in cams])
        with torch.no_grad():
            jit = torch.jit.trace(jit, example, check_trace=False)
    jit.save(str(out / "student_jit.pt"))
    (out / "policy.json").write_text(json.dumps(dict(
        cameras=cams, image_width=image.width, image_height=image.height, action_scale=env.cfg.action_scale,
        episode_s=env.episode_s(), gripper_step=GRIPPER_STEP, rate_hz=1.0 / (env.cfg.sim.dt * env.cfg.decimation),
        history=env.cfg.history,
        proprio=["one step: joint angles (left 1-6, right 1-6), gripper openings (left, right)", "0.1 x their velocities",
                 "last targets, same layout", "time / episode_s",
                 "then the previous `history` steps, newest first (an episode's first step repeated before it)",
                 "then the previous `history` actions, newest first (zero before the episode's first)"]), indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--teacher", type=Path, required=True, help="teacher checkpoint (grind.tasks.plug_usb.train)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--num-envs", type=int, default=256)
    ap.add_argument("--demo", type=Path)
    ap.add_argument("--iterations", type=int, default=500)
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--resume", type=Path, help="student checkpoint to continue from")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--encoder", choices=("dino", "cnn"), default="dino")
    args = ap.parse_args()

    import warp as wp
    wp.config.enable_backward = False
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, enable_cameras=True).app

    import torch
    from isaaclab_rl.rsl_rl import RslRlVecEnvWrapper
    from isaaclab_rl.rsl_rl.utils import check_rsl_rl_version, create_rsl_rl_runner, handle_deprecated_rsl_rl_cfg

    from .env import ACTIONS, OBSERVATIONS, PlugUsbEnv, make_cfg, replay_episodes

    torch.manual_seed(args.seed)
    cfg = make_cfg(str(args.scene), num_envs=args.num_envs, cameras=True)
    width = torch.load(args.teacher, map_location="cpu", weights_only=False)["actor_state_dict"]["mlp.0.weight"].shape[1]
    cfg.history = (width - OBSERVATIONS) // (OBSERVATIONS + ACTIONS)    # the teacher's; the student gets the same
    cfg.observation_space = width
    if args.demo:
        replay_episodes(cfg, str(args.demo))
    cfg.seed = args.seed
    env = RslRlVecEnvWrapper(PlugUsbEnv(cfg), clip_actions=1.0)
    agent = handle_deprecated_rsl_rl_cfg(agent_cfg(args.iterations, args.steps, args.encoder), check_rsl_rl_version())
    agent.seed = args.seed
    args.out.mkdir(parents=True, exist_ok=True)
    runner = create_rsl_rl_runner(env, agent, log_dir=str(args.out))
    runner.load(str(args.resume or args.teacher), load_cfg=None if args.resume else {"teacher": True, "iteration": False},
                strict=True)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)
    export(runner, env.unwrapped, args.out / "export")
    env.close()
    app.close()


if __name__ == "__main__":
    main()
