"""Simulation URDF of the bimanual YAM station, derived from the vendor URDF in the i2rt submodule.

    python -m grind.robots.sim_urdf          # writes runs/robots/yam_station_sim.urdf

The vendor file is a visual/kinematic model.  Kinematics, inertias and visual meshes are kept as they are;
four things are added or changed because a physics simulator needs them:

* mesh paths  - rewritten relative to the output file, so they keep pointing into the submodule;
* collision   - the vendor file has none.  Arm links collide with their visual mesh (importers take its convex
                hull or decomposition).  The camera bodies get none: they touch nothing in a replay and their
                hulls would only add contacts next to the fingers;
* finger pads - each fingertip mesh is L-shaped and the two interleave, so their convex hulls would fill the
                gap between the fingers.  Each finger instead gets one box whose face is flush with the mesh's
                inner (gripping) face over the last 57 mm of the finger;
* mimic       - the real gripper is one mechanism driving both fingers; the vendor file has two independent
                prismatic joints.  The second finger mimics the first;
* limits      - the vendor effort/velocity limits are placeholders (1 and 1) that importers would enforce as
                drive caps.  They are raised to generous bounds; they are not motor specifications.
"""
from __future__ import annotations

import argparse
import copy
import os
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import trimesh
from scipy.spatial.transform import Rotation

from .urdf import Urdf

ROOT = Path(__file__).resolve().parents[2]
VENDOR_URDF = ROOT / ("third_party/i2rt/i2rt/robot_models/station/yam_station_linear_4310_d405/"
                      "yam_station_linear_4310_d405.urdf")
SIM_URDF = ROOT / "runs/robots/yam_station_sim.urdf"
ARMS = ("left", "right")

# Tool-centre frame in the flange (`{arm}_gripper`) frame, from the station model's README: the flange turned
# 90 deg about z and moved 144.65 mm along z to the centre of the fingertip facets.  The fingers close along its y.
FLANGE_T_TCP = np.array([[0.0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 1, 0.14465], [0, 0, 0, 1]])

PAD_THICKNESS = 0.008                  # m, along the closing direction
PAD_SPAN = (-0.055, 0.002)             # m, extent along the finger (TCP z)
REVOLUTE_LIMITS = dict(effort="40", velocity="6")        # N m, rad/s
PRISMATIC_LIMITS = dict(effort="30", velocity="0.5")     # N, m/s


def finger_pad(vendor: Urdf, arm: str, finger: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Collision box of one fingertip link: (centre xyz, rpy, size), in the link frame."""
    poses = vendor.fk({})
    tcp, link = poses[f"{arm}_gripper"][0] @ FLANGE_T_TCP, poses[finger][0]
    link_T_tcp = np.linalg.inv(link) @ tcp
    points = trimesh.transform_points(vendor.meshes[finger].vertices, np.linalg.inv(link_T_tcp))   # in the TCP frame
    tip = points[(points[:, 2] > PAD_SPAN[0]) & (points[:, 2] < PAD_SPAN[1])]
    side = np.sign(np.median(points[:, 1]))                    # which side of the closing axis the finger is on
    inner = tip[:, 1].max() if side < 0 else tip[:, 1].min()   # its gripping face
    width = 2 * float(np.percentile(np.abs(tip[:, 0]), 90))
    centre = link_T_tcp[:3, :3] @ [0.0, inner + side * PAD_THICKNESS / 2, np.mean(PAD_SPAN)] + link_T_tcp[:3, 3]
    rpy = Rotation.from_matrix(link_T_tcp[:3, :3]).as_euler("xyz")
    return centre, rpy, np.array([width, PAD_THICKNESS, PAD_SPAN[1] - PAD_SPAN[0]])


def build_sim_urdf(out: Path | str = SIM_URDF, vendor_urdf: Path | str = VENDOR_URDF) -> Path:
    out, vendor_urdf = Path(out), Path(vendor_urdf)
    vendor = Urdf(vendor_urdf)
    tree = ET.parse(vendor_urdf)
    robot = tree.getroot()
    fingers = {f"{arm}_tip_{side}": arm for arm in ARMS for side in ("left", "right")}
    for link in robot.findall("link"):
        name = link.get("name")
        for visual in link.findall("visual"):
            mesh = visual.find("geometry/mesh")
            mesh.set("filename", os.path.relpath((vendor_urdf.parent / mesh.get("filename")).resolve(), out.parent.resolve()))
            if "camera" not in name and name not in fingers:
                collision = ET.SubElement(link, "collision")
                if visual.find("origin") is not None:
                    collision.append(copy.deepcopy(visual.find("origin")))
                collision.append(copy.deepcopy(visual.find("geometry")))
        if name in fingers:
            centre, rpy, size = finger_pad(vendor, fingers[name], name)
            collision = ET.SubElement(link, "collision")
            ET.SubElement(collision, "origin", xyz=" ".join(f"{v:.6f}" for v in centre), rpy=" ".join(f"{v:.6f}" for v in rpy))
            ET.SubElement(ET.SubElement(collision, "geometry"), "box", size=" ".join(f"{v:.4f}" for v in size))
    for joint in robot.findall("joint"):
        limit = joint.find("limit")
        if limit is not None:
            for key, value in (REVOLUTE_LIMITS if joint.get("type") == "revolute" else PRISMATIC_LIMITS).items():
                limit.set(key, value)
        for arm in ARMS:
            if joint.get("name") == f"{arm}_joint8":
                ET.SubElement(joint, "mimic", joint=f"{arm}_joint7", multiplier="1", offset="0")
    out.parent.mkdir(parents=True, exist_ok=True)
    tree.write(out)
    return out


def ensure_sim_urdf() -> Path:
    """The default simulation URDF, built on first use."""
    return SIM_URDF if SIM_URDF.exists() else build_sim_urdf()


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=SIM_URDF)
    print(build_sim_urdf(ap.parse_args().out))


if __name__ == "__main__":
    main()
