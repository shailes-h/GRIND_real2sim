"""Inverse dynamics of the station model: the joint torques a motion needs.

Pure numpy (no simulator).  Recursive Newton-Euler over the URDF tree, for many time steps at once, without
gravity (the real controller compensates it and the simulated links are weightless in the same sense, see
`grind.sim.control`).  Masses, centres of mass and inertia tensors are the URDF's, which is also what the
simulator is built from, so the torques are the ones its arms need.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np

from ..robots.urdf import Urdf, rpy_matrix


def _inertials(urdf: Urdf) -> dict[str, tuple[float, np.ndarray, np.ndarray]]:
    """Link -> mass, centre of mass and inertia tensor about it, both in the link frame."""
    out = {}
    for link in ET.parse(urdf.path).getroot().findall("link"):
        inertial = link.find("inertial")
        if inertial is None:
            continue
        origin, i = inertial.find("origin"), inertial.find("inertia").attrib
        R = rpy_matrix([float(v) for v in origin.get("rpy", "0 0 0").split()])
        tensor = np.array([[i["ixx"], i["ixy"], i["ixz"]], [i["ixy"], i["iyy"], i["iyz"]], [i["ixz"], i["iyz"], i["izz"]]], float)
        out[link.get("name")] = (float(inertial.find("mass").get("value")), np.array([float(v) for v in origin.get("xyz").split()]),
                                 R @ tensor @ R.T)
    return out


def inverse_dynamics(urdf: Urdf, position: dict[str, np.ndarray], velocity: dict[str, np.ndarray],
                     acceleration: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Joint name -> (T,) positions, velocities and accelerations (rad | m, per s, per s2) gives joint name ->
    (T,) torques | forces (N m | N) that produce the accelerations.  Mimic joints must be given like any other."""
    n = len(next(iter(position.values())))
    poses = urdf.fk(position)
    zero = np.zeros((n, 3))
    omega, alpha, accel = {urdf.root: zero}, {urdf.root: zero}, {urdf.root: zero}
    axes = {}
    for j in urdf._order:
        R, r = poses[j.child][:, :3, :3], poses[j.child][:, :3, 3] - poses[j.parent][:, :3, 3]
        wp, ap = omega[j.parent], alpha[j.parent]
        omega[j.child], alpha[j.child] = wp, ap
        accel[j.child] = accel[j.parent] + np.cross(ap, r) + np.cross(wp, np.cross(wp, r))
        if j.type == "fixed":
            continue
        z = axes[j.name] = R @ j.axis
        qd, qdd = velocity[j.name][:, None], acceleration[j.name][:, None]
        if j.type == "prismatic":
            accel[j.child] = accel[j.child] + z * qdd + 2 * np.cross(wp, z * qd)
        else:
            omega[j.child] = wp + z * qd
            alpha[j.child] = ap + z * qdd + np.cross(wp, z * qd)

    force = {link: np.zeros((n, 3)) for link in urdf.links}
    moment = {link: np.zeros((n, 3)) for link in urdf.links}          # about the link origin
    for link, (mass, com, tensor) in _inertials(urdf).items():
        R, w, a = poses[link][:, :3, :3], omega[link], alpha[link]
        c = R @ com
        inertia = R @ tensor @ R.transpose(0, 2, 1)
        f = mass * (accel[link] + np.cross(a, c) + np.cross(w, np.cross(w, c)))
        force[link] += f
        moment[link] += np.einsum("nij,nj->ni", inertia, a) + np.cross(w, np.einsum("nij,nj->ni", inertia, w)) + np.cross(c, f)
    torque = {}
    for j in reversed(urdf._order):
        if j.type != "fixed":
            torque[j.name] = np.einsum("ni,ni->n", axes[j.name], force[j.child] if j.type == "prismatic" else moment[j.child])
        r = poses[j.child][:, :3, 3] - poses[j.parent][:, :3, 3]
        force[j.parent] += force[j.child]
        moment[j.parent] += moment[j.child] + np.cross(r, force[j.child])
    return torque
