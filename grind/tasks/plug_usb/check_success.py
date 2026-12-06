"""Check the plug_usb success rule on states built to pass or to fool it (one simulated copy per case).

    $GRIND_LAB_PYTHON -m grind.tasks.plug_usb.check_success runs/live/scenes/plug_usb/scene.json \
        --states runs/live/scenes/plug_usb/replay/states.npz

Every case starts from a frame of a successful ground-truth replay (`replay --states`), changed or not, and holds
still for 1 s.  Prints one JSON line per case (what the rule said, what it should say) and exits non-zero if any
case is wrong.  Cases:
- done: the replay's last frame (plug reseated, both grippers open) is a success, but only after `SUCCESS_HOLD` steps;
- holding: seated after coming out, right gripper still closed on the plug;
- left_closed: the last frame with the left gripper closed;
- never_out: the first frame (plug in its start port) with both grippers opened;
- on_side: the last frame with the hub turned onto its side;
- beside_hub: the plug carried low beside the hub (no port near the tip) counts as out;
- in_start_port: the first frame, the plug in its port, is not out.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

HOLD_S = 1.0
BESIDE_S = 45.0                # the replay carries the plug below the top face, beside the hub, here
HOLDING_S = 70.0               # seated again, the right gripper not yet open


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("scene", type=Path)
    ap.add_argument("--states", type=Path, required=True)
    args = ap.parse_args()

    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True).app

    import numpy as np
    import torch

    from .env import SUCCESS_HOLD, PlugUsbEnv, make_cfg

    cases = ("done", "holding", "left_closed", "never_out", "on_side", "beside_hub", "in_start_port")
    cfg = make_cfg(str(args.scene), num_envs=len(cases))
    cfg.episode_length_s = 1e6
    cfg.retention_range = None
    env = PlugUsbEnv(cfg)
    env.reset()
    d = np.load(args.states)
    fps = 30
    last = len(d["targets"]) - 1
    frame = dict(done=last, holding=int(HOLDING_S * fps), left_closed=last, never_out=0, on_side=last,
                 beside_hub=int(BESIDE_S * fps), in_start_port=0)
    state = {k: torch.tensor(np.stack([d[k][frame[c]] for c in cases]), device=env.device) for k in d.files}
    state = {k: v.float() if k != "was_out" else v.bool() for k, v in state.items()}
    i = {c: n for n, c in enumerate(cases)}
    state["targets"][i["left_closed"], 12] = 0.0
    state["targets"][i["never_out"], 12:] = 1.0
    # the hub on its side: turned 90 deg about its own x axis, lifted so it rests on the table
    width = env.scene_info["hub"]["size"][1]
    pose = state["hub_pose"][i["on_side"]]
    from isaaclab.utils.math import quat_mul
    turn = torch.tensor([math.sin(math.pi / 4), 0.0, 0.0, math.cos(math.pi / 4)], device=env.device)
    pose[3:7] = quat_mul(pose[None, 3:7], turn[None])[0]
    pose[2] += width / 2 + 0.002
    env.restore(state)

    action = torch.zeros(len(cases), 14, device=env.device)
    action[:, 12:] = 2.0 * state["targets"][:, 12:] - 1.0
    first_success = [None] * len(cases)
    s0 = env.task_state()
    out0 = s0["out"].tolist()
    for step in range(int(HOLD_S * fps)):
        env.step(action)
        for n in range(len(cases)):
            if first_success[n] is None and bool(env.success[n]):
                first_success[n] = step + 1
    s = env.task_state()
    expect = dict(done=True, holding=False, left_closed=False, never_out=False, on_side=False)
    wrong = 0
    for c, n in i.items():
        row = dict(case=c, frame=frame[c], success_at_step=first_success[n], seated=bool(s["seated"][n]),
                   released=bool(s["released"][n]), was_out=bool(env.was_out[n]), upright=bool(env.hub_upright()[n]),
                   out_at_start=out0[n])
        if c in expect:
            ok = (first_success[n] is not None) == expect[c]
            if c == "done":
                ok = ok and first_success[n] >= SUCCESS_HOLD
        else:
            ok = out0[n] == (c == "beside_hub")
        row["ok"] = ok
        wrong += not ok
        print(json.dumps(row), flush=True)
    app.close()
    sys.exit(1 if wrong else 0)


if __name__ == "__main__":
    main()
