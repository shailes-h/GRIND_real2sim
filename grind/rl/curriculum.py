"""Task-agnostic curricula, judged on the policy's own episodes.

`StartCurriculum`: where practice episodes start on the ground-truth replay's clock.  The replay is cut into
bins of `bin_s` seconds; each bin keeps the success rate of the episodes started in it, and starts are drawn
from the bins on the frontier, neither mastered nor hopeless (between `low` and `high`, after Florensa et al.
2017, "Reverse curriculum generation"), with a `floor` weight for the others so none is forgotten.  The hard
sections of a task (an insertion, a regrasp) get the practice without being named: no window, no task
knowledge.  Bins not yet tried count as frontier.

`Ramp`: a randomisation scale that widens from `start` to 1 in `step`s.  The episodes started at the edge of
the present range (at least `EDGE` of it) are judged against all episodes started in the same range: when the
edge succeeds nearly as often (`ratio`), the range widens.  Relative, so it works whatever the task's success
level, and it holds still while the policy is still learning the task itself (`min_success`).

Both keep their state in `state_dict()` so a resumed run continues where it was.
"""
from __future__ import annotations

import math

import torch

EDGE = 0.9                     # |u| of some range dimension at least this share of the range: an edge episode (27 %)


class StartCurriculum:
    def __init__(self, frames: int, fps: float = 30.0, bin_s: float = 1.0, low: float = 0.1, high: float = 0.9,
                 floor: float = 0.05, rate: float = 0.02, device="cpu"):
        self.frames, self.bin_k = frames, max(1, int(round(bin_s * fps)))
        self.bins = math.ceil(frames / self.bin_k)
        self.low, self.high, self.floor, self.rate = low, high, floor, rate
        self.device = device
        self.p = torch.full((self.bins,), float("nan"), device=device)        # success per bin; nan: not tried
        self.tries = torch.zeros(self.bins, device=device)

    def weights(self) -> torch.Tensor:
        frontier = torch.isnan(self.p) | ((self.p >= self.low) & (self.p <= self.high))
        return torch.where(frontier, torch.ones_like(self.tries), torch.full_like(self.tries, self.floor))

    def sample(self, n: int) -> torch.Tensor:
        """(n,) replay frames to start at."""
        if n == 0:
            return torch.zeros(0, dtype=torch.long, device=self.device)
        b = torch.multinomial(self.weights(), n, replacement=True)
        k = b * self.bin_k + torch.randint(0, self.bin_k, (n,), device=self.device)
        return k.clamp(max=self.frames - 1)

    def record(self, start_k: torch.Tensor, succeeded: torch.Tensor):
        """Episodes that ended: the frame each started at and whether it succeeded."""
        if len(start_k) == 0:
            return
        b = (start_k // self.bin_k).clamp(0, self.bins - 1)
        count = torch.bincount(b, minlength=self.bins).float()
        wins = torch.bincount(b, weights=succeeded.float(), minlength=self.bins)
        seen = count > 0
        keep = (1 - self.rate) ** count                                     # each episode moves p by `rate`
        mean = wins / count.clamp(min=1)
        old = torch.where(torch.isnan(self.p), mean, self.p)
        self.p = torch.where(seen, keep * old + (1 - keep) * mean, self.p)
        self.tries += count

    def summary(self) -> dict:
        p = self.p.nan_to_num(-1.0)
        w = self.weights()
        return dict(frontier_bins=int((w == 1).sum()), mastered_bins=int((p > self.high).sum()),
                    hopeless_bins=int(((p >= 0) & (p < self.low)).sum()),
                    frontier_from_s=float((w == 1).nonzero()[0, 0] * self.bin_k / 30.0) if (w == 1).any() else -1.0)

    def state_dict(self) -> dict:
        return dict(p=self.p.tolist(), tries=self.tries.tolist())

    def load_state_dict(self, d: dict):
        if len(d["p"]) == self.bins:
            self.p = torch.tensor(d["p"], device=self.device)
            self.tries = torch.tensor(d["tries"], device=self.device)


class Ramp:
    def __init__(self, start: float = 1.0, step: float = 0.1, judge: int = 2048, ratio: float = 0.8,
                 min_success: float = 0.2):
        self.scale, self.step, self.judge, self.ratio, self.min_success = min(start, 1.0), step, judge, ratio, min_success
        self.level = 0                       # bumps with every change: episodes are judged in the range they began in
        self._reset()

    def _reset(self):
        self.edge_tries = self.edge_wins = self.all_tries = self.all_wins = 0

    def record(self, level: torch.Tensor, edge: torch.Tensor, succeeded: torch.Tensor) -> bool:
        """Episodes that ended: the range level they started at, whether they started at its edge, and success.
        Returns True when the range widened."""
        now = level == self.level
        self.all_tries += int(now.sum())
        self.all_wins += int((succeeded & now).sum())
        self.edge_tries += int((edge & now).sum())
        self.edge_wins += int((succeeded & edge & now).sum())
        if self.scale >= 1.0 or self.edge_tries < self.judge:
            return False
        rate_all = self.all_wins / max(self.all_tries, 1)
        rate_edge = self.edge_wins / max(self.edge_tries, 1)
        widen = rate_all >= self.min_success and rate_edge >= self.ratio * rate_all
        if widen:
            self.scale = min(1.0, self.scale + self.step)
            self.level += 1
        self._reset()
        return widen

    def state_dict(self) -> dict:
        return dict(scale=self.scale, level=self.level)

    def load_state_dict(self, d: dict):
        self.scale, self.level = d["scale"], d["level"]
        self._reset()
