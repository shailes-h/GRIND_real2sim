"""Where along the ground truth a task is hard, before any learning: the successful replay's own actions (its targets
as the action prior at full weight, the policy silent), started all along the replay with the arm targets jolted
as in drills.  Per start second, the share that still succeed.

    $GRIND_LAB_PYTHON -m grind.rl.scan plug_usb runs/live/scenes/plug_usb/scene.json \
        --demo runs/live/scenes/plug_usb/replay/states.npz --out runs/live/scenes/plug_usb/difficulty.json

Reading it:
  - late starts must succeed often (the replay works from its own late states): if not, the scene or the success
    rule is wrong, and training will not fix it (`ok` is false and the stage fails);
  - a drop going back in time marks a hard section (an insertion, a regrasp): the replay alone rarely gets
    through it, so the policy must learn it.  Drills (`grind.rl.curriculum.StartCurriculum`) find it themselves;
    the scan shows it beforehand and makes a plot (`--plot`) for a person to check.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LATE_S = 3.0                   # s before the replay's success (`grind.rl.audit`): starts in this window ...
LATE_SUCCESS = 0.5             # ... must succeed at least this often with the replay's own actions
DROP = 0.25                    # a hard section: success this much lower than one second later


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task")
    ap.add_argument("scene", type=Path)
    ap.add_argument("--demo", type=Path, required=True, help="states.npz of a successful replay")
    ap.add_argument("--out", type=Path, required=True, help="difficulty.json")
    ap.add_argument("--plot", type=Path, help="png of success against start time")
    ap.add_argument("--num-envs", type=int, default=2048)
    ap.add_argument("--noise", type=float, default=0.01, help="rad, std of the start's arm target jolt (as drills)")
    ap.add_argument("--dr-scale", type=float, default=0.0, help="share of the workpiece's randomised range")
    ap.add_argument("--bin-s", type=float, default=1.0)
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import time

    import numpy as np
    import torch

    from .env import FPS, replay_episodes
    from .task import load
    task = load(args.task)
    t0 = time.time()
    frames = len(np.load(args.demo)["targets"])
    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs)
    replay_episodes(cfg, str(args.demo), demo_fraction=1.0)
    cfg.prior_path, cfg.drill_prior, cfg.drill_noise = str(args.demo), True, args.noise
    cfg.drill_window_s, cfg.drill_episode_s = (0.0, frames / FPS), 5.0       # uniform starts; end with the replay
    cfg.dr_scale = args.dr_scale
    env = task.ENV(cfg)
    env.reset()
    from .audit import along_replay, judge
    from .env import SUCCESS_HOLD
    d = np.load(args.demo)
    demo = {k: torch.tensor(d[k], device=env.device) for k in d.files}
    replay = judge(*[v.numpy() for v in along_replay(env, demo).values()], FPS, SUCCESS_HOLD)
    success_k = int(replay["success_from_s"] * FPS) if replay["success_from_s"] is not None else frames
    env.prior_weight = lambda: 1.0
    ended = []                                  # (start frame, succeeded) of each copy's first scan episode
    judge = env._judge
    counted = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def record(env_ids):                        # only first episodes: later ones would favour the short (successful) ones
        ids = env_ids[(env.start_k[env_ids] >= 0) & ~counted[env_ids]]
        ended.append(torch.stack([env.start_k[ids], env.succeeded[ids].long()], 1).cpu())
        counted[ids] = True
        judge(env_ids)

    env._judge = record
    env.start_k[:] = -1                         # what came before is not a scan episode
    env.reset()                                 # every copy starts a scan episode
    zero = torch.zeros(env.num_envs, 14, device=env.device)
    first_round = env.start_k.clone()
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for _ in range(int(env.max_episode_length)):
        _, _, terminated, truncated, _ = env.step(zero)
        finished |= terminated | truncated
        if finished.all():
            break
    e = torch.cat(ended).numpy() if ended else np.zeros((0, 2), int)
    bin_k = int(args.bin_s * FPS)
    bins = int(np.ceil(frames / bin_k))
    b = np.minimum(e[:, 0] // bin_k, bins - 1)
    tries = np.bincount(b, minlength=bins)
    wins = np.bincount(b, weights=e[:, 1], minlength=bins)
    rate = np.where(tries > 0, wins / np.maximum(tries, 1), np.nan)
    late = e[(e[:, 0] >= success_k - int(LATE_S * FPS)) & (e[:, 0] < success_k)]
    late_rate = float(late[:, 1].mean()) if len(late) else 0.0
    hard = [dict(at_s=round(i * args.bin_s, 1), success=round(float(rate[i]), 3), next=round(float(rate[i + 1]), 3))
            for i in range(bins - 1) if not np.isnan(rate[i]) and not np.isnan(rate[i + 1]) and rate[i] < rate[i + 1] - DROP]
    result = dict(task=args.task, demo=str(args.demo), noise=args.noise, dr_scale=args.dr_scale, bin_s=args.bin_s,
                  episodes=int(len(e)), started=int((first_round >= 0).sum()),
                  success_by_start=[None if np.isnan(r) else round(float(r), 3) for r in rate],
                  tries_by_start=tries.tolist(), replay_success_s=replay["success_from_s"],
                  late_success=round(late_rate, 3), hard_sections=hard,
                  ok=bool(late_rate >= LATE_SUCCESS), wall_s=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("success_by_start", "tries_by_start")}, indent=1))
    if args.plot:
        plot(result, args.plot)
    app.close()


def plot(result: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    r = np.array([np.nan if v is None else v for v in result["success_by_start"]])
    t = np.arange(len(r)) * result["bin_s"]
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t, r, color="#2a6fdb", lw=1.8)
    for h in result["hard_sections"]:
        ax.axvspan(h["at_s"], h["at_s"] + result["bin_s"], color="#d94a38", alpha=0.25, lw=0)
    ax.set_xlabel("start time on the replay (s)")
    ax.set_ylabel("success, replay's own actions")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"{result['task']}: difficulty along the ground truth (jolt {result['noise']} rad); red: hard sections")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
