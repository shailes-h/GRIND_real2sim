"""URDF forward kinematics and visual meshes in numpy (no simulator).

Batched over time: every joint value is a (T,) array and every link pose a (T, 4, 4) array
expressed in the frame of the URDF's root link.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

import numpy as np
import trimesh


def rpy_matrix(rpy) -> np.ndarray:
    """URDF fixed-axis roll/pitch/yaw: R = Rz(yaw) Ry(pitch) Rx(roll)."""
    r, p, y = rpy
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(elem) -> np.ndarray:
    o = elem.find("origin")
    T = np.eye(4)
    if o is not None:
        T[:3, :3] = rpy_matrix([float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def _rotations(axis: np.ndarray, angle: np.ndarray) -> np.ndarray:
    """(T,) angles about one unit axis -> (T, 4, 4), by Rodrigues' formula."""
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = angle[:, None, None]
    T = np.tile(np.eye(4), (len(angle), 1, 1))
    T[:, :3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)
    return T


def _translations(axis: np.ndarray, dist: np.ndarray) -> np.ndarray:
    T = np.tile(np.eye(4), (len(dist), 1, 1))
    T[:, :3, 3] = dist[:, None] * axis
    return T


@dataclass(frozen=True)
class Joint:
    name: str
    type: str                # revolute | continuous | prismatic | fixed
    parent: str
    child: str
    origin: np.ndarray       # 4x4, child joint frame in the parent link frame at q = 0
    axis: np.ndarray         # unit vector in the joint frame
    lower: float
    upper: float
    mimic: tuple[str, float, float] | None   # (joint, multiplier, offset)


@dataclass(frozen=True)
class Visual:
    mesh: Path
    origin: np.ndarray       # 4x4, mesh frame in the link frame
    scale: np.ndarray


class Urdf:
    def __init__(self, path: Path | str):
        self.path = Path(path)
        root = ET.parse(self.path).getroot()
        self.links = [l.get("name") for l in root.findall("link")]
        self.visuals: dict[str, list[Visual]] = {}
        for l in root.findall("link"):
            for v in l.findall("visual"):
                m = v.find("geometry/mesh")
                if m is not None:
                    file = self.path.parent / m.get("filename").removeprefix("package://")   # absolute names stay absolute
                    scale = np.array([float(x) for x in m.get("scale", "1 1 1").split()])
                    self.visuals.setdefault(l.get("name"), []).append(Visual(file, _origin(v), scale))
        self.inertials: dict[str, tuple[float, np.ndarray]] = {}      # link -> mass (kg), centre of mass in the link frame
        for l in root.findall("link"):
            if l.find("inertial/mass") is not None:
                self.inertials[l.get("name")] = (float(l.find("inertial/mass").get("value")), _origin(l.find("inertial"))[:3, 3])
        self.joints: dict[str, Joint] = {}
        for j in root.findall("joint"):
            axis, lim, mim = j.find("axis"), j.find("limit"), j.find("mimic")
            a = np.array([float(v) for v in axis.get("xyz").split()]) if axis is not None else np.array([1.0, 0, 0])
            self.joints[j.get("name")] = Joint(
                name=j.get("name"), type=j.get("type"), parent=j.find("parent").get("link"),
                child=j.find("child").get("link"), origin=_origin(j), axis=a / np.linalg.norm(a),
                lower=float(lim.get("lower", "-inf")) if lim is not None else -np.inf,
                upper=float(lim.get("upper", "inf")) if lim is not None else np.inf,
                mimic=(mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))) if mim is not None else None)
        children = {j.child for j in self.joints.values()}
        (self.root,) = [l for l in self.links if l not in children]
        self._order = self._topological_order()

    def _topological_order(self) -> list[Joint]:
        by_parent: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            by_parent.setdefault(j.parent, []).append(j)
        order, stack = [], [self.root]
        while stack:
            for j in by_parent.get(stack.pop(), []):
                order.append(j)
                stack.append(j.child)
        return order

    def fk(self, q: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Joint name -> (T,) values gives link name -> (T, 4, 4) poses in the root frame.

        Joints missing from `q` follow their mimic source if they have one and sit at zero otherwise.
        """
        q = {k: np.atleast_1d(np.asarray(v, float)) for k, v in q.items()}
        unknown = set(q) - {j.name for j in self.joints.values() if j.type != "fixed"}
        if unknown:
            raise KeyError(f"not movable joints of {self.path.name}: {sorted(unknown)}")
        n = max((len(v) for v in q.values()), default=1)
        poses = {self.root: np.tile(np.eye(4), (n, 1, 1))}
        for j in self._order:
            T = poses[j.parent] @ j.origin
            if j.type != "fixed":
                if j.name in q:
                    v = q[j.name]
                elif j.mimic is not None:
                    src, mult, off = j.mimic
                    v = q.get(src, np.zeros(1)) * mult + off
                else:
                    v = np.zeros(1)
                v = np.broadcast_to(v, (n,))
                T = T @ (_translations(j.axis, v) if j.type == "prismatic" else _rotations(j.axis, v))
            poses[j.child] = T
        return poses

    @cached_property
    def meshes(self) -> dict[str, trimesh.Trimesh]:
        """One visual mesh per link, in the link frame."""
        out = {}
        for link, visuals in self.visuals.items():
            parts = []
            for v in visuals:
                m = trimesh.load_mesh(v.mesh)
                m.apply_scale(v.scale)
                m.apply_transform(v.origin)
                parts.append(m)
            out[link] = trimesh.util.concatenate(parts)
        return out
