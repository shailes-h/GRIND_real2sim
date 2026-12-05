"""Simulation assets of the plug_usb scene: the hub with its cable and plug, and the rig's robot.

    python -m grind.tasks.plug_usb.assets --out runs/live/scenes/plug_usb/assets

hub_assembly.usda   one articulation with a floating root: the hub body, a cable of `CABLE_SEGMENTS` capsules
                    (each bend is two hinge joints through a small node), and the plug at its end.  Collision
                    shapes are boxes and capsules only, so thousands of copies run on the GPU:
                      hub   a slab under the port cavities and boxes around them, so each USB-A port is a real
                            12.5 x 5.2 x 13 mm cavity; the switch rockers are low boxes on the top face;
                      plug  the metal shell (12.0 x 4.5 x 12 mm, the USB-A plug) and the moulded body behind it.
                    The initial cable shape is solved so that the plug sits in its start port.
robot.urdf          the station URDF with the right arm where `grind.live.calibrate` found it, and the finger
                    mimic tag removed (both fingers get the same target from the environment).

Sizes are the measured ones (`grind.tasks.plug_usb.measure.HUB`) and the USB-A standard's; masses and the
cable's bending stiffness are typical values for such parts (no scale on this rig), to be refined from probes.
"""
from __future__ import annotations

import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ...robots.sim_urdf import SIM_URDF, ensure_sim_urdf
from .measure import HUB, model_features

# ----- parts -----
PORT_CAVITY = (0.0125, 0.0052, 0.013)   # m, USB-A receptacle opening (x along the hub, y across) and depth
SHELL = (0.0120, 0.0045, 0.012)         # m, USB-A plug shell
BODY = (0.0155, 0.0080, 0.022)          # m, moulded plug body behind the shell
SHELL_CHAMFER = 0.0006                  # m, per side at the shell's front edge
SHELL_CHAMFER_DEPTH = 0.0012            # m
SWITCH = (0.0145, 0.0100, 0.0015)       # m, rocker switch: footprint and height above the top face
CABLE_LENGTH = 0.38                     # m, from the hub's end to the plug body (top image of the first rig)
CABLE_RADIUS = 0.0018                   # m
CABLE_SEGMENTS = 8
HUB_MASS = 0.075                        # kg
PLUG_MASS = 0.008
BEND_LIMIT_DEG = 170.0                  # each cable hinge; the cable folds back on itself beyond
CABLE_MASS = 0.012                      # whole cable
EXIT = np.array([-HUB["size"][0] / 2, 0.0, HUB["size"][2] / 2])   # where the cable leaves the hub, hub frame


def port_pose(i: int) -> np.ndarray:
    """4x4 of the plug frame (origin at the shell tip, +z out of the plug toward the cable) when fully seated
    in port i, in the hub frame (origin at the bottom-face centre)."""
    _, ports = model_features()
    T = np.eye(4)
    T[:3, 3] = [ports[i, 0], ports[i, 1], HUB["size"][2] - PORT_CAVITY[2] + 0.001]
    return T


PLUG_BACK = SHELL[2] + BODY[2]          # m, plug frame z of the point where the cable leaves the plug


def hub_boxes() -> list[tuple[str, np.ndarray, np.ndarray]]:
    """(name, centre, size) of the hub's collision boxes in the hub frame."""
    L, W, H = HUB["size"]
    cx, cy, cd = PORT_CAVITY
    _, ports = model_features()
    switches, _ = model_features()
    py = ports[0, 1]
    boxes = [("slab", np.array([0, 0, (H - cd) / 2]), np.array([L, W, H - cd]))]
    z, h = H - cd / 2, cd
    lo, hi = py - cy / 2, py + cy / 2
    boxes.append(("side_neg", np.array([0, (-W / 2 + lo) / 2, z]), np.array([L, lo + W / 2, h])))
    boxes.append(("side_pos", np.array([0, (hi + W / 2) / 2, z]), np.array([L, W / 2 - hi, h])))
    edges = [-L / 2] + [e for x in ports[:, 0] for e in (x - cx / 2, x + cx / 2)] + [L / 2]
    for k in range(0, len(edges), 2):
        a, b = edges[k], edges[k + 1]
        boxes.append((f"web_{k // 2}", np.array([(a + b) / 2, py, z]), np.array([b - a, cy, h])))
    for i, s in enumerate(switches):
        boxes.append((f"switch_{i}", np.array([s[0], s[1], H + SWITCH[2] / 2]), np.array(SWITCH)))
    return boxes


# ----- cable shape -----
def chain_poses(angles: np.ndarray, root: np.ndarray) -> list[np.ndarray]:
    """Poses (hub frame) of the cable segments for joint angles (N, 2): each segment starts where the previous
    ended, turned about its own y then z; segment axis is its local +x."""
    l = CABLE_LENGTH / CABLE_SEGMENTS
    T, out = root.copy(), []
    for a, b in angles:
        R = np.eye(4)
        R[:3, :3] = Rotation.from_euler("YZ", [a, b]).as_matrix()      # intrinsic: the y hinge, then the z hinge
        T = T @ R
        out.append(T.copy())
        step = np.eye(4)
        step[0, 3] = l
        T = T @ step
    out.append(T)            # end of the last segment
    return out


CABLE_ROOT = np.eye(4)
CABLE_ROOT[:3, :3] = Rotation.from_euler("z", np.pi).as_matrix()      # leaves the hub along -x
CABLE_ROOT[:3, 3] = EXIT


def T_plug_in_end() -> np.ndarray:
    """The cable-end frame expressed in the plug frame (rigid: the cable is glued into the plug's back)."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler("y", np.pi / 2).as_matrix()        # end frame x along plug -z (into the plug)
    T[:3, 3] = [0, 0, PLUG_BACK]
    return T


def solve_cable(target_plug: np.ndarray, side: float = 1.0) -> np.ndarray:
    """Joint angles (N, 2) that bring the plug to `target_plug` (hub frame) with a smooth cable lying off the
    hub: a loop on the side `side` (+1: +y) of the hub, as on the first rig."""
    n = CABLE_SEGMENTS
    target_end = target_plug @ T_plug_in_end()

    l = CABLE_LENGTH / CABLE_SEGMENTS
    half = np.array([HUB["size"][0] / 2, HUB["size"][1] / 2, (HUB["size"][2] + SWITCH[2]) / 2]) + CABLE_RADIUS + 0.001
    box_centre = np.array([0, 0, (HUB["size"][2] + SWITCH[2]) / 2])
    plug_half = np.array([BODY[0] / 2, BODY[1] / 2, PLUG_BACK / 2]) + CABLE_RADIUS
    plug_centre = target_plug[:3, 3] + target_plug[:3, 2] * PLUG_BACK / 2

    def depth_inside(p, centre, half_size):
        return np.clip(np.min(half_size - np.abs(p - centre), axis=1), 0, None)

    def residual(x):
        a = x.reshape(n, 2)
        poses = chain_poses(a, CABLE_ROOT)
        end = poses[-1]
        r = [50 * (end[:3, 3] - target_end[:3, 3]), 1.0 * (end[:3, :3] - target_end[:3, :3]).ravel()]
        r.append(0.02 * np.diff(a, axis=0).ravel())                     # smooth
        # points along every segment: above the table, outside the hub and the plug
        pts = np.array([T[:3, 3] + T[:3, 0] * l * f for T in poses[:-1] for f in np.linspace(0.1, 0.9, 5)])
        r.append(30 * np.clip(CABLE_RADIUS - pts[:, 2], 0, None))
        r.append(0.3 * pts[:, 2])                                        # gravity: low where it can be
        r.append(30 * depth_inside(pts[5:], box_centre, half))          # the first points leave the hub's end
        r.append(30 * depth_inside(pts[:-5], plug_centre, plug_half))
        return np.concatenate([np.ravel(v) for v in r])

    best = None
    for bend in (1.2, 1.6, 2.0):
        x0 = np.zeros((n, 2))
        x0[:, 1] = -side * np.pi * bend / n
        fit = least_squares(residual, x0.ravel())
        if best is None or fit.cost < best.cost:
            best = fit
    angles = best.x.reshape(n, 2)
    end = chain_poses(angles, CABLE_ROOT)[-1]
    err = np.linalg.norm(end[:3, 3] - target_end[:3, 3])
    turn = np.degrees(Rotation.from_matrix(end[:3, :3].T @ target_end[:3, :3]).magnitude())
    if err > 1e-3 or turn > 2.0:
        raise RuntimeError(f"cable shape: plug misses its port by {err * 1000:.1f} mm and {turn:.1f} deg")
    return angles


# ----- USD -----
def _box(stage, path, centre, size, colour, collide=True):
    from pxr import Gf, UsdGeom, UsdPhysics
    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    xf = UsdGeom.Xformable(cube)
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    xf.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    if collide:
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
    return cube


def shell_points() -> np.ndarray:
    """(12, 3) corners of the plug shell, plug frame: a box with its front edges chamfered by `SHELL_CHAMFER`
    over the first `SHELL_CHAMFER_DEPTH` (real shells are rounded there), which is what lets a plug a few tenths
    of a millimetre off the port's axis slide in instead of catching on the rim."""
    w, t, h = SHELL
    c = SHELL_CHAMFER
    rect = lambda a, b, z: [(x, y, z) for x in (-a / 2, a / 2) for y in (-b / 2, b / 2)]
    return np.array(rect(w - 2 * c, t - 2 * c, 0.0) + rect(w, t, SHELL_CHAMFER_DEPTH) + rect(w, t, h))


def _convex(stage, path, points, colour):
    """A convex collision mesh (the hull of `points`) with matching visual faces."""
    from pxr import Gf, UsdGeom, UsdPhysics
    from scipy.spatial import ConvexHull
    hull = ConvexHull(points)
    faces = []
    for simplex, eq in zip(hull.simplices, hull.equations):      # outward winding
        a, b, c = points[simplex]
        if np.dot(np.cross(b - a, c - a), eq[:3]) < 0:
            simplex = simplex[[0, 2, 1]]
        faces.append(simplex)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr([Gf.Vec3f(*map(float, q)) for q in points])
    mesh.CreateFaceVertexCountsAttr([3] * len(faces))
    mesh.CreateFaceVertexIndicesAttr([int(i) for f in faces for i in f])
    mesh.CreateDisplayColorAttr([Gf.Vec3f(*colour)])
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
    return mesh


def _set_pose(prim, T):
    from pxr import Gf, UsdGeom
    xf = UsdGeom.Xformable(prim)
    xf.ClearXformOpOrder()
    q = Rotation.from_matrix(T[:3, :3]).as_quat()       # x y z w
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, T[:3, 3])))
    xf.AddOrientOp().Set(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))


def _body(stage, path, T, mass, inertia=None, centre=None):
    """Rigid body; without `inertia` PhysX derives it from the collision shapes at the given mass."""
    from pxr import Gf, UsdGeom, UsdPhysics
    xf = UsdGeom.Xform.Define(stage, path)
    _set_pose(xf.GetPrim(), T)
    UsdPhysics.RigidBodyAPI.Apply(xf.GetPrim())
    mass_api = UsdPhysics.MassAPI.Apply(xf.GetPrim())
    mass_api.CreateMassAttr(float(mass))
    if inertia is not None:
        mass_api.CreateDiagonalInertiaAttr(Gf.Vec3f(*map(float, inertia)))
        mass_api.CreateCenterOfMassAttr(Gf.Vec3f(*map(float, centre if centre is not None else (0, 0, 0))))
    return xf.GetPrim()


def _revolute(stage, path, body0, body1, T0, T1, axis):
    """Hinge with its frame at T0 in body0 and T1 in body1."""
    from pxr import Gf, UsdPhysics
    j = UsdPhysics.RevoluteJoint.Define(stage, path)
    j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    j.CreateAxisAttr(axis)
    for local_pos, local_rot, T in ((j.CreateLocalPos0Attr, j.CreateLocalRot0Attr, T0), (j.CreateLocalPos1Attr, j.CreateLocalRot1Attr, T1)):
        q = Rotation.from_matrix(T[:3, :3]).as_quat()
        local_pos(Gf.Vec3f(*map(float, T[:3, 3])))
        local_rot(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    j.CreateLowerLimitAttr(-BEND_LIMIT_DEG)
    j.CreateUpperLimitAttr(BEND_LIMIT_DEG)
    return j


def build_hub_assembly(out: Path, start_port: int = HUB["plug_port"]) -> dict:
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

    stage = Usd.Stage.CreateNew(str(out))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/hub_assembly")
    stage.SetDefaultPrim(root.GetPrim())

    # materials: plastic hub and plug, rubber cable
    def material(name, static, dynamic):
        m = UsdShade.Material.Define(stage, f"/hub_assembly/materials/{name}")
        api = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        api.CreateStaticFrictionAttr(static)
        api.CreateDynamicFrictionAttr(dynamic)
        api.CreateRestitutionAttr(0.0)
        return m

    plastic, rubber = material("plastic", 0.35, 0.3), material("rubber", 0.6, 0.5)

    def bind(prim, mat):
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.weakerThanDescendants, "physics")

    hub = _body(stage, "/hub_assembly/hub", np.eye(4), HUB_MASS)
    UsdPhysics.ArticulationRootAPI.Apply(hub)
    # PhysX schemas written by name, so building needs only usd-core
    hub.AddAppliedSchema("PhysxArticulationAPI")
    hub.CreateAttribute("physxArticulation:enabledSelfCollisions", Sdf.ValueTypeNames.Bool).Set(True)
    white, black = (0.92, 0.92, 0.9), (0.05, 0.05, 0.05)
    for name, c, s in hub_boxes():
        box = _box(stage, f"/hub_assembly/hub/{name}", c, s, black if name.startswith("switch") else white)
        bind(box.GetPrim(), plastic)
    # dark floors of the port cavities (visual only) so the ports read as holes in images
    _, ports = model_features()
    for i, p in enumerate(ports):
        _box(stage, f"/hub_assembly/hub/port_floor_{i}", [p[0], p[1], HUB["size"][2] - PORT_CAVITY[2] + 0.0005],
             [PORT_CAVITY[0], PORT_CAVITY[1], 0.001], black, collide=False)

    # cable: segment k is a capsule along +x of its frame; between segments a node body carries the second hinge
    angles = solve_cable(port_pose(start_port))
    poses = chain_poses(angles, CABLE_ROOT)
    l = CABLE_LENGTH / CABLE_SEGMENTS
    seg_mass = CABLE_MASS / CABLE_SEGMENTS
    parent, parent_T = "/hub_assembly/hub", np.eye(4)
    joints = []
    for k in range(CABLE_SEGMENTS):
        T_seg = poses[k]
        # the frame at the joint before rotation: previous end (or the cable root)
        T_joint_parent = (CABLE_ROOT if k == 0 else poses[k - 1] @ _tx(l))
        node_T = T_joint_parent @ _rot("y", angles[k, 0])
        # the node between the two hinges of a bend: a small mass with a sane inertia keeps the chain well conditioned
        node = _body(stage, f"/hub_assembly/node_{k}", node_T, seg_mass * 0.2, inertia=[2e-8] * 3)
        # joint frames: position 0 is a straight cable; the authored bodies give the solved shape
        _revolute(stage, f"/hub_assembly/joints/bend_y_{k}", parent, node.GetPath(),
                  np.linalg.inv(parent_T) @ T_joint_parent, np.eye(4), "Y")
        transverse = seg_mass * l ** 2 / 12
        seg = _body(stage, f"/hub_assembly/cable_{k}", T_seg, seg_mass, inertia=[max(transverse / 20, 1e-9), transverse, transverse],
                    centre=(l / 2, 0, 0))
        _revolute(stage, f"/hub_assembly/joints/bend_z_{k}", node.GetPath(), seg.GetPath(),
                  np.eye(4), np.eye(4), "Z")
        cap = UsdGeom.Capsule.Define(stage, f"/hub_assembly/cable_{k}/shape")
        cap.CreateAxisAttr("X")
        cap.CreateRadiusAttr(CABLE_RADIUS)
        cap.CreateHeightAttr(max(l - 2 * CABLE_RADIUS, 1e-4))
        UsdGeom.Xformable(cap).AddTranslateOp().Set(Gf.Vec3d(l / 2, 0, 0))
        cap.CreateDisplayColorAttr([Gf.Vec3f(0.85, 0.85, 0.85)])
        UsdPhysics.CollisionAPI.Apply(cap.GetPrim())
        bind(cap.GetPrim(), rubber)
        joints += [f"bend_y_{k}", f"bend_z_{k}"]
        parent, parent_T = seg.GetPath(), T_seg
    # plug, fixed to the last segment's end
    T_plug = poses[-1] @ np.linalg.inv(T_plug_in_end())
    plug = _body(stage, "/hub_assembly/plug", T_plug, PLUG_MASS)
    fixed = UsdPhysics.FixedJoint.Define(stage, "/hub_assembly/joints/plug_fixed")
    fixed.CreateBody0Rel().SetTargets([parent])
    fixed.CreateBody1Rel().SetTargets([plug.GetPath()])
    T_rel = np.linalg.inv(parent_T) @ T_plug
    q = Rotation.from_matrix(T_rel[:3, :3]).as_quat()
    fixed.CreateLocalPos0Attr(Gf.Vec3f(*map(float, T_rel[:3, 3])))
    fixed.CreateLocalRot0Attr(Gf.Quatf(float(q[3]), float(q[0]), float(q[1]), float(q[2])))
    fixed.CreateLocalPos1Attr(Gf.Vec3f(0, 0, 0))
    fixed.CreateLocalRot1Attr(Gf.Quatf(1, 0, 0, 0))
    shell = _convex(stage, "/hub_assembly/plug/shell", shell_points(), (0.75, 0.75, 0.78))
    body = _box(stage, "/hub_assembly/plug/body", [0, 0, SHELL[2] + BODY[2] / 2], BODY, (0.8, 0.8, 0.8))
    for prim in (shell, body):
        bind(prim.GetPrim(), plastic)
    # self-collision is on (the plug must collide with its own hub), so bodies that touch at a joint are filtered
    touching = [("hub", "cable_0")] + [(f"cable_{k}", f"cable_{k + 1}") for k in range(CABLE_SEGMENTS - 1)] + \
               [(f"cable_{CABLE_SEGMENTS - 2}", "plug"), (f"cable_{CABLE_SEGMENTS - 1}", "plug")]
    for a, b in touching:
        UsdPhysics.FilteredPairsAPI.Apply(stage.GetPrimAtPath(f"/hub_assembly/{a}")).CreateFilteredPairsRel().AddTarget(f"/hub_assembly/{b}")
    # small contact offsets: the shell has 0.25-0.35 mm of play in its port
    for prim in stage.Traverse():
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            prim.AddAppliedSchema("PhysxCollisionAPI")
            prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(0.0008)
            prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(0.0)
    stage.GetRootLayer().Save()
    return dict(cable_joints=joints, initial_cable_angles=angles.tolist(), start_port=start_port,
                plug_in_hub=T_plug.round(6).tolist())


def _tx(d: float) -> np.ndarray:
    T = np.eye(4)
    T[0, 3] = d
    return T


def _rot(axis: str, angle: float) -> np.ndarray:
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler(axis, angle).as_matrix()
    return T


LINK_PAINT = dict(black=(0.03, 0.03, 0.035, 1.0), white=(0.85, 0.85, 0.85, 1.0), silver=(0.45, 0.47, 0.49, 1.0))


def build_robot_urdf(out: Path, calibration: dict) -> Path:
    """Station URDF with the calibrated right base and no finger mimic."""
    src = ensure_sim_urdf()
    tree = ET.parse(src)
    robot = tree.getroot()
    D = np.array(calibration["right_links_transform"])
    for joint in robot.findall("joint"):
        if joint.get("name") == "right_base_joint":
            o = joint.find("origin")
            T = np.eye(4)
            T[:3, 3] = [float(v) for v in o.get("xyz").split()]
            T = D @ T
            o.set("xyz", " ".join(f"{v:.6f}" for v in T[:3, 3]))
            o.set("rpy", " ".join(f"{v:.6f}" for v in Rotation.from_matrix(T[:3, :3]).as_euler("xyz")))
        mimic = joint.find("mimic")
        if mimic is not None:
            joint.remove(mimic)
    # the vendor's colours are CAD placeholders: paint the links like the real arms (black housings, white upper
    # arm and forearm tubes, silver camera bodies), since the cameras of the vision policy see them
    for m in robot.findall("material"):
        robot.remove(m)
    for k, (name, rgba) in enumerate(LINK_PAINT.items()):
        m = ET.Element("material", name=name)
        ET.SubElement(m, "color", rgba=" ".join(map(str, rgba)))
        robot.insert(k, m)
    for link in robot.findall("link"):
        paint = "white" if link.get("name").endswith(("link2", "link3")) else "silver" if link.get("name").endswith("camera") else "black"
        for m in link.iter("material"):
            m.attrib = dict(name=paint)
            for child in list(m):
                m.remove(child)
    # mesh paths stay valid relative to the new location
    for mesh in robot.iter("mesh"):
        path = (src.parent / mesh.get("filename")).resolve()
        mesh.set("filename", str(path))
    tree.write(out)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--calibration", type=Path, default=Path("runs/live/rig/calibration.json"))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    info = build_hub_assembly(args.out / "hub_assembly.usda")
    build_robot_urdf(args.out / "robot.urdf", json.loads(args.calibration.read_text()))
    (args.out / "assets.json").write_text(json.dumps(info, indent=1))
    print(json.dumps({k: v for k, v in info.items() if k != "initial_cable_angles"}, indent=1))


if __name__ == "__main__":
    main()
