"""Safe motion of the live bimanual YAM through the follower servers (`lerobot.scripts.setup_bi_yam_servers`).

Run from .venv-lerobot (portal).  Every move is planned in joint space and checked before it starts:

* joint limits of the URDF;
* every sampled pose along the path keeps the arm's links above the table by `TABLE_MARGIN` and its fingertip
  centre above `keep_above` (e.g. an object's top plus a margin), and keeps the two arms' link origins
  `ARM_GAP` apart;
* speed: the path is a cosine blend timed so no joint exceeds `MAX_SPEED`.

While it runs, a move stops (the arm holds where it is) if the arm lags its command by more than `MAX_LAG`
or a joint torque leaves its band by more than `MAX_EXTRA_TORQUE` (both mean it is touching something it
should not).  Kinematics are the station model with the rig's calibration (`grind.live.calibrate`).
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..robots.yam import YamStation

PORTS = dict(left=1235, right=1234)
RATE = 50                     # Hz, command rate
MAX_SPEED = 0.35              # rad/s, fastest joint during planned moves
TABLE_MARGIN = 0.03           # m, lowest any arm link origin may go above the table
ARM_GAP = 0.12                # m, closest two link origins of different arms may come
MAX_LAG = 0.12                # rad, command - position before a move is stopped
MAX_EXTRA_TORQUE = np.array([8.0, 14.0, 14.0, 5.0, 4.0, 4.0])   # N m above the move's starting torque (gravity changes too)


class Unsafe(RuntimeError):
    pass


def load_station(calibration: Path | str = "runs/live/rig/calibration.json") -> tuple[YamStation, dict]:
    cal = json.loads(Path(calibration).read_text())
    return YamStation(right_transform=cal["right_links_transform"]), cal


@dataclass
class Plan:
    arm: str
    path: np.ndarray        # (N, 7) joint + gripper targets at RATE
    reason: str = ""


class Rig:
    def __init__(self, calibration: Path | str = "runs/live/rig/calibration.json", table_z: float = 0.0):
        import portal
        self.station, self.cal = load_station(calibration)
        self.table_z = table_z
        self.keep_out = None        # (centre xy, radius): where `keep_above` applies; None = everywhere
        self.clients = {arm: portal.Client(f"localhost:{port}") for arm, port in PORTS.items()}
        limits = self.station.urdf.joints
        self.lower = {a: np.array([limits[f"{a}_joint{i + 1}"].lower for i in range(6)]) for a in PORTS}
        self.upper = {a: np.array([limits[f"{a}_joint{i + 1}"].upper for i in range(6)]) for a in PORTS}

    # ----- state -----
    def q(self, arm: str) -> np.ndarray:
        return np.asarray(self.clients[arm].get_joint_pos().result(), float)

    def obs(self, arm: str) -> dict:
        return {k: np.asarray(v, float) for k, v in self.clients[arm].get_observations().result().items()}

    def state(self) -> np.ndarray:
        """(14,) both arms, the `YamStation` state vector."""
        return np.concatenate([self.q("left"), self.q("right")])

    def pose(self, link: str, state: np.ndarray) -> np.ndarray:
        return self.station.link_poses(state[None])[link][0]

    # ----- kinematics -----
    def ik_look(self, arm: str, state: np.ndarray, eye: np.ndarray, target: np.ndarray, up_hint=None,
                iterations: int = 200) -> np.ndarray:
        """Joint angles (6,) that put the arm's wrist camera at `eye` with its optical axis toward `target`
        (station frame), roll left free; damped least squares from the current state."""
        a = 0 if arm == "left" else 7
        link = f"{arm}_camera"
        axis = (target - eye) / np.linalg.norm(target - eye)
        s = state.copy()

        def err(st):
            T = self.pose(link, st)
            return np.concatenate([T[:3, 3] - eye, 0.3 * (T[:3, 2] - axis)])

        for _ in range(iterations):
            e = err(s)
            if np.linalg.norm(e[:3]) < 5e-4 and np.linalg.norm(e[3:]) < 0.3 * 0.01:
                break
            J = np.zeros((6, 6))
            for j in range(6):
                d = s.copy()
                d[a + j] += 1e-4
                J[:, j] = (err(d) - e) / 1e-4
            step = -J.T @ np.linalg.solve(J @ J.T + 1e-3 * np.eye(6), e)
            s[a:a + 6] = np.clip(s[a:a + 6] + np.clip(step, -0.1, 0.1), self.lower[arm], self.upper[arm])
        e = err(s)
        if np.linalg.norm(e[:3]) > 3e-3 or np.linalg.norm(e[3:]) > 0.3 * 0.05:
            raise Unsafe(f"{arm}: no IK solution for eye {eye.round(3)} (error {np.round(e, 4)})")
        return s[a:a + 6]

    # ----- planning -----
    def plan(self, arm: str, target: np.ndarray, keep_above: float | None = None) -> Plan:
        """Joint-space path from where the arm is to `target` (6 or 7 values; the gripper stays if 6)."""
        start = self.state()
        a = 0 if arm == "left" else 7
        q0 = start[a:a + 7]
        q1 = np.concatenate([target, q0[6:]]) if len(target) == 6 else np.asarray(target, float)
        if np.any(q1[:6] < self.lower[arm] - 1e-3) or np.any(q1[:6] > self.upper[arm] + 1e-3):
            raise Unsafe(f"{arm}: target outside the joint limits")
        duration = max(1.5, np.abs(q1[:6] - q0[:6]).max() / MAX_SPEED * np.pi / 2)
        n = int(duration * RATE)
        s = 0.5 - 0.5 * np.cos(np.pi * np.arange(1, n + 1) / n)
        path = q0 + s[:, None] * (q1 - q0)
        states = np.repeat(start[None], n, 0)
        states[:, a:a + 7] = path
        self.check(arm, states[:: max(1, n // 40)], keep_above)
        return Plan(arm, path)

    def check(self, arm: str, states: np.ndarray, keep_above: float | None):
        poses = self.station.link_poses(states)
        other = "right" if arm == "left" else "left"
        mine = [l for l in poses if l.startswith(arm) and l != f"{arm}_base"]
        theirs = [l for l in poses if l.startswith(other)]
        for l in mine:
            z = poses[l][:, 2, 3]
            if z.min() < self.table_z + TABLE_MARGIN and "link1" not in l:
                raise Unsafe(f"{arm}: {l} would come {1000 * (z.min() - self.table_z):.0f} mm above the table")
        tcp = self.station.tcp_poses(states)[arm][:, :3, 3]
        if keep_above is not None:
            near = np.ones(len(tcp), bool) if self.keep_out is None else \
                np.linalg.norm(tcp[:, :2] - self.keep_out[0], axis=1) < self.keep_out[1]
            low = tcp[near, 2].min() if near.any() else np.inf
            if low < keep_above:
                raise Unsafe(f"{arm}: fingertips would go down to z = {low:.3f} m over the object, below {keep_above:.3f}")
            if tcp[:, 2].min() < self.table_z + TABLE_MARGIN:
                raise Unsafe(f"{arm}: fingertips would come within {TABLE_MARGIN * 1000:.0f} mm of the table")
        P = np.stack([poses[l][:, :3, 3] for l in mine], 1)
        Q = np.stack([poses[l][:, :3, 3] for l in theirs], 1)
        gap = np.linalg.norm(P[:, :, None] - Q[:, None], axis=-1).min()
        if gap < ARM_GAP:
            raise Unsafe(f"{arm}: would come within {1000 * gap:.0f} mm of the other arm")

    # ----- execution -----
    def run(self, plan: Plan, log: list | None = None):
        client = self.clients[plan.arm]
        base = self.obs(plan.arm)["joint_eff"]
        t0 = time.monotonic()
        for k, cmd in enumerate(plan.path):
            client.command_joint_pos(cmd).result()
            o = self.obs(plan.arm)
            lag = np.abs(cmd[:6] - o["joint_pos"]).max()
            extra = np.abs(o["joint_eff"] - base) - MAX_EXTRA_TORQUE
            if log is not None:
                log.append(dict(t=time.monotonic() - t0, cmd=cmd.tolist(), q=o["joint_pos"].tolist(), eff=o["joint_eff"].tolist()))
            if lag > MAX_LAG or np.any(extra > 0):
                client.command_joint_pos(np.concatenate([o["joint_pos"], cmd[6:]])).result()
                raise Unsafe(f"{plan.arm}: stopped at step {k}: lag {lag:.3f} rad, torque over band {np.round(extra, 2)}")
            time.sleep(max(0.0, t0 + (k + 1) / RATE - time.monotonic()))

    def move(self, arm: str, target: np.ndarray, keep_above: float | None = None, log: list | None = None):
        self.run(self.plan(arm, target, keep_above), log)
