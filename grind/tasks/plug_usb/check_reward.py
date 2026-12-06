"""Check the plug_usb reward's phase levels (`reward.phase_level`) for the traps that stall learning, on many random
task states (torch only, no simulator).  Prints one line per check and exits non-zero if any fails.

  order       every state of a phase pays less than every state of the next (pull < held insert < seated < success)
  grasp       out of the grasp pays less than any state in it (dropping or knocking the plug away never pays)
  toward      each step toward the goal never lowers the level: closer to the plug, higher, nearer the port's axis,
              less tilted, lower over the port, a gripper more open once seated
  steep       each sub-goal is worth a clear step (>= MIN_STEP), not a flat stretch the policy cannot feel
"""
from __future__ import annotations

import math
import sys

import torch

from .reward import RELEASED, phase_level

HELD_DISTANCE, HELD_OPENING = 0.04, 0.3      # as env: the plug is in the right grasp
MIN_STEP = 0.3                               # levels (x 0.1 per step in the reward)


def states(n: int, gen: torch.Generator) -> dict[str, torch.Tensor]:
    u = lambda *shape: torch.rand(*shape, generator=gen)
    s = dict(grip_dist=0.3 * u(n), lift=u(n), lateral=10 ** (-5 + 4 * u(n)), tilt=(math.pi / 2) * u(n),
             depth=-0.003 + 0.053 * u(n), opening=u(n, 2))
    s["opening"][:, 1] = torch.where(u(n) < 0.5, 0.3 * u(n), s["opening"][:, 1])       # half of them closed
    s["grip_dist"] = torch.where(u(n) < 0.5, HELD_DISTANCE * u(n), s["grip_dist"])     # half of them close
    s["held"] = (s["grip_dist"] < HELD_DISTANCE) & (s["opening"][:, 1] < HELD_OPENING)
    return s


def level(s, *, was_out, seated=False, success=False):
    n = len(s["lift"])
    flag = lambda v: v if torch.is_tensor(v) else torch.full((n,), v, dtype=torch.bool)
    return phase_level(**s, was_out=flag(was_out), seated=flag(seated), success=flag(success))


def main(n: int = 200_000) -> int:
    gen = torch.Generator().manual_seed(0)
    s = states(n, gen)
    held = s["held"]
    pull, insert = level(s, was_out=False), level(s, was_out=True)
    seated, success = level(s, was_out=True, seated=True), level(s, was_out=True, seated=True, success=True)
    results = []

    def check(name, ok, detail):
        results.append(bool(ok))
        print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")

    check("order pull < held insert", pull.max() < insert[held].min(),
          f"pull max {pull.max():.3f}, held insert min {insert[held].min():.3f}")
    check("order insert < seated", insert.max() < seated.min(), f"insert max {insert.max():.3f}, seated min {seated.min():.3f}")
    check("order seated < success", seated.max() < success.min(), f"seated max {seated.max():.3f}, success {success.min():.3f}")
    check("grasp: out of the grasp < any held insert", insert[~held].max() < insert[held].min(),
          f"not held max {insert[~held].max():.3f}, held min {insert[held].min():.3f}")
    check("grasp: holding the plug while lifting pays", (pull[held & (s['lift'] > 0.5)].min() >
                                                         pull[~held & (s['lift'] > 0.5)].min()).item(),
          "lifting in the grasp vs not")

    def toward(name, key, change, mask, **flags):
        t = {k: v.clone() for k, v in s.items()}
        t[key] = change(t[key])
        if key in ("grip_dist", "opening"):     # held follows the geometry
            t["held"] = (t["grip_dist"] < HELD_DISTANCE) & (t["opening"][:, 1] < HELD_OPENING)
        before, after = level(s, **flags), level(t, **flags)
        if key == "opening":                    # opening the right gripper lets go: compare within held states
            mask = mask & (t["held"] == s["held"])
        worse = (after < before - 1e-6) & mask
        check(f"toward: {name}", not worse.any(), f"{int(worse.sum())} of {int(mask.sum())} states lose")

    toward("closer to the plug (first port)", "grip_dist", lambda v: 0.9 * v, torch.ones(n, dtype=torch.bool), was_out=False)
    toward("higher, in the grasp", "lift", lambda v: (v + 0.05).clamp(max=1), held, was_out=False)
    toward("nearer the port axis, in the grasp", "lateral", lambda v: 0.9 * v, held, was_out=True)
    toward("less tilted, in the grasp", "tilt", lambda v: 0.9 * v, held, was_out=True)
    toward("lower over the port, in the grasp", "depth", lambda v: torch.where(v > 0, 0.9 * v, v), held, was_out=True)
    toward("a gripper more open, seated", "opening", lambda v: (v + 0.05).clamp(max=1), torch.ones(n, dtype=torch.bool),
           was_out=True, seated=True)

    # steep: one state per sub-goal, just before and at it (held, upright plug, 5 mm above the seat unless said)
    def one(**kw):
        base = dict(grip_dist=0.02, lift=0.0, lateral=0.05, tilt=0.0, depth=0.005, opening=[0.16, 0.0], held=True)
        base.update(kw)
        t = {k: torch.tensor([v], dtype=torch.float32) if k != "held" else torch.tensor([v]) for k, v in base.items()}
        t["opening"] = t["opening"].reshape(1, 2)
        return t

    steps = [
        ("grasp the plug", one(held=False, grip_dist=0.06), one(), dict(was_out=False)),
        ("pull it half out", one(), one(lift=0.5), dict(was_out=False)),
        ("over a port (3 cm -> 5 mm)", one(lateral=0.03), one(lateral=0.005), dict(was_out=True)),
        ("fine-aligned (3 mm -> 0.5 mm)", one(lateral=0.003), one(lateral=0.0005), dict(was_out=True)),
        ("upright (20 deg -> 2 deg)", one(lateral=0.0005, tilt=math.radians(20)), one(lateral=0.0005, tilt=math.radians(2)),
         dict(was_out=True)),
        ("down over the port (10 mm -> 1 mm)", one(lateral=0.0003, depth=0.01), one(lateral=0.0003, depth=0.001),
         dict(was_out=True)),
        ("seat it (best hover -> seated, closed)", one(lateral=0.0, depth=0.0), one(lateral=0.0, depth=0.0),
         (dict(was_out=True), dict(was_out=True, seated=True))),
        ("open the right gripper", one(opening=[0.16, 0.0]), one(opening=[0.16, RELEASED]), dict(was_out=True, seated=True)),
        ("open the left gripper", one(opening=[0.16, RELEASED]), one(opening=[RELEASED, RELEASED]),
         dict(was_out=True, seated=True)),
        ("hold it released (success)", one(opening=[RELEASED, RELEASED]), one(opening=[RELEASED, RELEASED]),
         (dict(was_out=True, seated=True), dict(was_out=True, seated=True, success=True))),
    ]
    for name, a, b, flags in steps:
        fa, fb = flags if isinstance(flags, tuple) else (flags, flags)
        gain = float(level(b, **fb) - level(a, **fa))
        check(f"steep: {name}", gain >= MIN_STEP, f"+{gain:.2f} levels")
    print(f"{sum(results)} of {len(results)} checks pass")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
