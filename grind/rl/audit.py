"""Check a task's reward and success rule along its own ground truth, before training on them.

    $GRIND_LAB_PYTHON -m grind.rl.audit plug_usb runs/live/scenes/plug_usb/scene.json \
        --demo runs/live/scenes/plug_usb/replay/states.npz --out runs/live/scenes/plug_usb/audit.json --plot audit.png

Every frame of the successful replay is put back into the simulator, one copy per frame, and stepped once with the
replay's own targets; then the task's reward level (`task_level`) and its success rule (`task_success_now`) are
read.  The ground truth does the task well, so along it:

  rises      the level, taken as its best over the last `SMOOTH_S`, never falls more than `DIP` below the best it
             reached before (a lasting fall is a trap: the reward pays less for a step the demonstrator had to take,
             so the policy will not take it).  Falls deeper than `LISTED` are listed in `dips` for QA to match
             against the GT video: the demonstrator may simply move away from the goal for a while;
  climbs     the level ends at least `CLIMB` above where it started (the reward sees the task's progress at all);
  success    the rule is false at the start, true at the end, and once it holds for `SUCCESS_HOLD` frames it does not
             flicker off and on again before the end (the rule tells success from passing through it).

`ok` is all three.  Exit status 1 otherwise.  The task's own `check_reward` (random states: phase order, no step
toward the goal lowers the level, each sub-goal worth a clear step) covers what the ground truth never visits.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

DIP = 2.0                      # levels (x 0.1 reward per step): plug_usb's GT falls 1.2 at most (the teleoperator
                               # carries the plug away from the port for 18 s); a phase out of order falls further
SMOOTH_S = 1.0                 # s: contact transients are not progress lost (plug_usb's inserter loses the fine
                               # alignment on the port's rim for ~0.4 s at a time, 2.8 levels deep)
LISTED = 1.0                   # levels: falls listed for QA
CLIMB = 5.0                    # levels


def along_replay(env, demo: dict) -> dict:
    """Per replay frame: reward level and success rule, from the frame's state stepped once with its targets."""
    import torch
    frames = len(demo["targets"])
    n = env.num_envs
    level, now = torch.zeros(frames), torch.zeros(frames, dtype=torch.bool)
    weight = env.prior_weight
    env.prior_weight = lambda: 0.0
    zero = torch.zeros(n, 14, device=env.device)
    for a in range(0, frames, n):
        k = torch.arange(a, min(a + n, frames), device=env.device)
        k = torch.cat([k, k[-1:].expand(n - len(k))])           # pad with the chunk's last frame
        env.restore({key: v[k] for key, v in demo.items()})
        env.ref_k[:], env.dr[:], env.drill[:] = k, 0.0, False
        env.episode_length_buf[:] = 0
        env.end_k[:] = 2 ** 62
        env.step(zero)
        s = env.task_state()
        m = min(n, frames - a)
        level[a:a + m] = env.task_level(s)[:m].cpu()
        now[a:a + m] = env.task_success_now(s)[:m].cpu()
    env.prior_weight = weight
    return dict(level=level, success_now=now)


def judge(level, now, fps: float, hold: int) -> dict:
    import numpy as np
    level, now = np.asarray(level, float), np.asarray(now, bool)
    w = max(1, round(SMOOTH_S * fps))
    recent = np.lib.stride_tricks.sliding_window_view(np.concatenate([np.full(w - 1, level[0]), level]), w).max(1)
    fall = np.maximum.accumulate(recent) - recent
    dips = np.nonzero(fall > LISTED)[0]
    runs, held_from = [], None                  # success runs of >= hold frames
    k = 0
    while k < len(now):
        if now[k]:
            j = k
            while j < len(now) and now[j]:
                j += 1
            if j - k >= hold:
                runs.append((k, j))
            k = j
        else:
            k += 1
    if runs:
        held_from = runs[0][0]
    flicker = len(runs) > 1
    dip_spans = []
    for k in dips:
        if dip_spans and k == dip_spans[-1][1] + 1:
            dip_spans[-1][1] = k
        else:
            dip_spans.append([k, k])
    checks = dict(rises=bool(fall.max() <= DIP), climbs=bool(level[-1] - level[0] >= CLIMB),
                  success=bool(not now[0] and now[-1] and held_from is not None and not flicker))
    return dict(ok=all(checks.values()), checks=checks, start_level=round(float(level[0]), 3),
                end_level=round(float(level[-1]), 3), max_level=round(float(level.max()), 3),
                success_from_s=None if held_from is None else round(held_from / fps, 2),
                success_runs_s=[[round(a / fps, 2), round(b / fps, 2)] for a, b in runs],
                dips=[dict(from_s=round(a / fps, 2), to_s=round(b / fps, 2),
                           worst=round(float(fall[a:b + 1].max()), 3)) for a, b in dip_spans],
                worst_fall=round(float(fall.max()), 3))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("task")
    ap.add_argument("scene", type=Path)
    ap.add_argument("--demo", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--plot", type=Path)
    ap.add_argument("--num-envs", type=int, default=1024)
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import time

    import numpy as np
    import torch

    from .env import FPS, SUCCESS_HOLD, replay_episodes
    from .task import finish, load
    task = load(args.task)
    t0 = time.time()
    cfg = task.make_cfg(str(args.scene), num_envs=args.num_envs)
    replay_episodes(cfg, str(args.demo), demo_fraction=0.0)
    cfg.workpiece_xy_noise = cfg.workpiece_yaw_noise = 0.0
    env = task.ENV(cfg)
    env.reset()
    d = np.load(args.demo)
    demo = {k: torch.tensor(d[k], device=env.device) for k in d.files}
    along = along_replay(env, {k: v.float() if v.dtype == torch.float64 else v for k, v in demo.items()})
    result = dict(task=args.task, demo=str(args.demo), frames=len(along["level"]),
                  **judge(along["level"].numpy(), along["success_now"].numpy(), FPS, SUCCESS_HOLD),
                  level=[round(float(v), 3) for v in along["level"][::3]], level_every_s=3 / FPS,
                  wall_s=round(time.time() - t0, 1))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k != "level"}, indent=1))
    if args.plot:
        plot(result, along, args.plot)
    finish(app, result["ok"])


def plot(result: dict, along: dict, path: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    level = along["level"].numpy()
    t = np.arange(len(level)) / 30.0
    fig, ax = plt.subplots(figsize=(10, 3.2))
    ax.plot(t, level, color="#2a6fdb", lw=1.5, label="reward level")
    ax.plot(t, np.maximum.accumulate(level), color="#888", lw=0.8, ls="--", label="best so far")
    for a, b in result["success_runs_s"]:
        ax.axvspan(a, b, color="#2e9e5b", alpha=0.2, lw=0)
    for dip in result["dips"]:
        ax.axvspan(dip["from_s"], dip["to_s"] + 1 / 30, color="#d94a38", alpha=0.35, lw=0)
    ax.set_xlabel("replay time (s)")
    ax.set_ylabel("level")
    ax.set_title(f"{result['task']}: reward along the ground truth ({'ok' if result['ok'] else 'FAILS: ' + ', '.join(k for k, v in result['checks'].items() if not v)}); "
                 f"green: success, red: falls > {LISTED:g} (1 s best)")
    ax.legend(loc="upper left", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


if __name__ == "__main__":
    main()
