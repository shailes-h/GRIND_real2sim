"""The simulated station: both YAM arms as one fixed-base articulation at the calibrated spacing, on a USD stage.

Runs inside Isaac Sim (import after `SimulationApp` exists).  World frame = station frame = left arm base.
"""
from __future__ import annotations

import hashlib
import json
import isaacsim.core.experimental.utils.app as app_utils
import isaacsim.core.experimental.utils.stage as stage_utils
import numpy as np
from isaacsim.core.experimental.prims import Articulation
from isaacsim.core.experimental.utils.semantics import add_labels
from pxr import Gf, PhysxSchema, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade, Vt

from ..robots.sim_urdf import ARMS, ensure_sim_urdf
from ..robots.yam import YamStation
from . import control
from .scene import Scene, SceneObject

ROBOT = "/World/robot"
OBJECTS = "/World/objects"
ROBOT_LABEL = "robot"
LIMIT_SLACK = 0.01          # rad; recorded joint angles pass the model's limits by up to 0.001 rad (encoder zero)
SOLVER_ITERATIONS = (32, 4)   # position, velocity
ROBOT_COLOUR = (0.03, 0.03, 0.035)
# Upper arm and forearm are white tubes between black motor housings on the recorded rigs.  Each is one mesh;
# the tube is the stretch of it between these heights (m, along the link's z) where the cross-section is narrow.
WHITE_TUBES = {"link2": (0.035, 0.225), "link3": (-0.205, -0.045)}
SILVER_COLOUR = (0.45, 0.47, 0.49)  # the camera bodies
TABLE_COLOUR = (0.75, 0.62, 0.45)


def robot_usd() -> str:
    """The simulation URDF converted to USD; converted again whenever the URDF changes."""
    urdf = ensure_sim_urdf()
    out = urdf.parent / "usd"
    record = out / "source.json"
    digest = hashlib.sha256(urdf.read_bytes()).hexdigest()
    if record.exists():
        cached = json.loads(record.read_text())
        if cached["sha256"] == digest:
            return cached["usd"]
    app_utils.enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    usd = URDFImporter(URDFImporterConfig(
        urdf_path=str(urdf), usd_path=str(out), fix_base=True, collision_type="Convex Decomposition",
        allow_self_collision=True, joint_drive_type="force", joint_target_type="position")).import_urdf()
    record.write_text(json.dumps(dict(sha256=digest, usd=usd)))
    return usd


def _surface(stage: Usd.Stage, path: str, colour, roughness: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    shader = UsdShade.Shader.Define(stage, path + "/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*colour))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def _friction(stage: Usd.Stage, path: str, static: float, dynamic: float) -> UsdShade.Material:
    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(static)
    api.CreateDynamicFrictionAttr(dynamic)
    api.CreateRestitutionAttr(0.0)
    return material


def link_prim(stage: Usd.Stage, link: str) -> Usd.Prim:
    (prim,) = [p for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)) if p.GetName() == link and p.HasAPI(UsdPhysics.RigidBodyAPI)]
    return prim


def _tube_faces(mesh: UsdGeom.Mesh, link: Usd.Prim, span: tuple[float, float]) -> UsdGeom.Subset:
    """The faces of a link's mesh whose centres lie within `span` along the link's z, as a material subset."""
    to_link = np.array(UsdGeom.XformCache().ComputeRelativeTransform(mesh.GetPrim(), link)[0])      # row vectors
    z = (np.c_[np.array(mesh.GetPointsAttr().Get()), np.ones(len(mesh.GetPointsAttr().Get()))] @ to_link)[:, 2]
    counts, indices = np.array(mesh.GetFaceVertexCountsAttr().Get()), np.array(mesh.GetFaceVertexIndicesAttr().Get())
    centre = np.add.reduceat(z[indices], np.cumsum(counts) - counts) / counts
    faces = np.flatnonzero((centre > span[0]) & (centre < span[1]))
    return UsdGeom.Subset.CreateGeomSubset(mesh, "tube", UsdGeom.Tokens.face, Vt.IntArray(faces.tolist()), UsdShade.Tokens.materialBind)


def _add_robot(stage: Usd.Stage, station: YamStation):
    stage_utils.add_reference_to_stage(robot_usd(), ROBOT, variants=[("Physics", "physx")])
    add_labels(ROBOT, labels=ROBOT_LABEL)
    joints = {p.GetName(): p for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)) if p.IsA(UsdPhysics.Joint)}

    # the measured spacing of the arm bases: the right base is welded to the left one
    weld = UsdPhysics.Joint(joints["right_base_joint"])
    position = Gf.Vec3f(weld.GetLocalPos0Attr().Get()) + Gf.Vec3f(*station.right_base_offset.tolist())
    weld.GetLocalPos0Attr().Set(position)
    link_prim(stage, "right_base").GetAttribute("xformOp:translate").Set(Gf.Vec3d(position))
    if station.right_base_yaw:          # and its turn about the vertical through it (`YamStation.right_base_yaw`)
        half = 0.5 * station.right_base_yaw
        turn = Gf.Quatf(float(np.cos(half)), 0.0, 0.0, float(np.sin(half)))
        weld.GetLocalRot0Attr().Set(turn * Gf.Quatf(weld.GetLocalRot0Attr().Get()))
        orient = link_prim(stage, "right_base").GetAttribute("xformOp:orient")
        if orient and orient.Get() is not None:       # the visual pose until physics takes over from the weld
            old = orient.Get()
            orient.Set(type(old)(Gf.Quatd(turn) * Gf.Quatd(old)))

    for name, joint in station.urdf.joints.items():
        if joint.type == "revolute":
            revolute = UsdPhysics.RevoluteJoint(joints[name])
            revolute.GetLowerLimitAttr().Set(float(np.degrees(joint.lower - LIMIT_SLACK)))
            revolute.GetUpperLimitAttr().Set(float(np.degrees(joint.upper + LIMIT_SLACK)))

    (root,) = [p for p in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)) if p.HasAPI(UsdPhysics.ArticulationRootAPI)]
    solver = PhysxSchema.PhysxArticulationAPI.Apply(root)
    solver.CreateEnabledSelfCollisionsAttr(True)      # arm against arm, finger against finger; neighbours never collide
    solver.CreateSolverPositionIterationCountAttr(SOLVER_ITERATIONS[0])
    solver.CreateSolverVelocityIterationCountAttr(SOLVER_ITERATIONS[1])

    pad = _friction(stage, "/World/materials/finger_pad", control.PAD_STATIC_FRICTION, control.PAD_DYNAMIC_FRICTION)
    dark = _surface(stage, "/World/materials/robot_dark", ROBOT_COLOUR, 0.45)
    white = _surface(stage, "/World/materials/robot_white", (0.85, 0.85, 0.85), 0.4)
    silver = _surface(stage, "/World/materials/robot_silver", SILVER_COLOUR, 0.3)
    for prim in Usd.PrimRange(stage.GetPrimAtPath(ROBOT)):
        if prim.GetName().endswith("_collision") and "_tip_" in prim.GetParent().GetName():      # fingertip hulls
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(pad, UsdShade.Tokens.weakerThanDescendants, "physics")
        if prim.IsInstance() and prim.GetName() in WHITE_TUBES:
            prim.SetInstanceable(False)         # this link's faces get two looks
            for mesh in Usd.PrimRange(prim):
                if mesh.IsA(UsdGeom.Mesh):
                    UsdShade.MaterialBindingAPI.Apply(mesh).Bind(dark)
                    subset = _tube_faces(UsdGeom.Mesh(mesh), prim.GetParent(), WHITE_TUBES[prim.GetName()])
                    UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(white)
        elif prim.IsInstance():         # link meshes are instances: their look is set from outside
            look = silver if prim.GetName().endswith("_camera") else dark
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(look, UsdShade.Tokens.strongerThanDescendants)


def _add_table(stage: Usd.Stage, scene: Scene):
    """Stand-in for a missing environment: a wide slab whose top is the supporting plane, and a lamp."""
    thickness = 0.05
    slab = UsdGeom.Cube.Define(stage, "/World/table")
    slab.AddTranslateOp().Set(Gf.Vec3d(0.3, -0.3, scene.table_z - thickness / 2))
    slab.AddScaleOp().Set(Gf.Vec3d(3.0, 3.0, thickness / 2))
    slab.CreateSizeAttr(2.0)
    UsdPhysics.CollisionAPI.Apply(slab.GetPrim())
    UsdShade.MaterialBindingAPI.Apply(slab.GetPrim()).Bind(_surface(stage, "/World/materials/table", TABLE_COLOUR, 0.6))
    dome = UsdLux.DomeLight.Define(stage, "/World/lights/dome")
    dome.CreateIntensityAttr(500.0)
    ceiling = UsdLux.RectLight.Define(stage, "/World/lights/ceiling")
    ceiling.CreateIntensityAttr(4000.0)
    ceiling.CreateWidthAttr(1.2)
    ceiling.CreateHeightAttr(1.2)
    ceiling.AddTranslateOp().Set(Gf.Vec3d(0.3, -0.3, 2.0))        # faces down (-z) as defined


def object_path(item: SceneObject) -> str:
    return f"{OBJECTS}/{item.name}"


def _add_object(stage: Usd.Stage, item: SceneObject):
    """The object's simulator bundle as authored (rigid body, collision pieces, mass, friction), at its initial pose."""
    prim = stage_utils.add_reference_to_stage(str(item.usd), object_path(item))
    if not prim.HasAPI(UsdPhysics.RigidBodyAPI):
        raise ValueError(f"{item.usd} is not a rigid body")
    xform = UsdGeom.Xformable(prim)
    xform.ClearXformOpOrder()
    xform.AddTransformOp().Set(Gf.Matrix4d(*item.initial.T.flatten().tolist()))
    add_labels(prim, labels=item.name)


def build(station: YamStation, scene: Scene) -> Usd.Stage:
    """A new stage with physics scene, robot, environment and objects.  Nothing is simulating yet."""
    stage = stage_utils.create_new_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    physics = UsdPhysics.Scene.Define(stage, "/World/physics")
    physics.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    physics.CreateGravityMagnitudeAttr(9.81)
    physx = PhysxSchema.PhysxSceneAPI.Apply(physics.GetPrim())
    physx.CreateSolverTypeAttr("TGS")
    physx.CreateEnableStabilizationAttr(False)
    physx.CreateEnableCCDAttr(True)             # thin objects ask for it
    _add_robot(stage, station)
    if scene.environment is None:
        _add_table(stage, scene)
    else:
        stage_utils.add_reference_to_stage(str(scene.environment), "/World/environment")
    for item in scene.objects:
        _add_object(stage, item)
    return stage


def articulation(reference_joints: list[str], servo: str) -> tuple[Articulation, np.ndarray]:
    """The robot with its drives set up (call once the stage is playing), and the DOF indices of `reference_joints`.

    Driven joints get the constants of `grind.sim.control` for `servo` (one of its SERVOS); the mirrored finger joints get no drive of
    their own (the mimic constraint moves them).  Gravity is off on every robot link: the real controller
    compensates it, and its residual is part of the recorded motion.
    """
    robot = Articulation(ROBOT)
    names = list(robot.dof_names)
    stiffness, damping = np.zeros(len(names), np.float32), np.zeros(len(names), np.float32)
    effort, speed = np.zeros(len(names), np.float32), np.full(len(names), control.FINGER_MAX_SPEED, np.float32)
    for arm in ARMS:
        for i in range(6):
            j = names.index(f"{arm}_joint{i + 1}")
            stiffness[j], damping[j] = (control.ARM_STIFFNESS, control.ARM_DAMPING) if servo == "stiff" else \
                (control.REAL_KP[i], control.REAL_KD[i])
            effort[j], speed[j] = control.ARM_MAX_EFFORT[i], control.ARM_MAX_SPEED[i]
        j = names.index(f"{arm}_joint7")
        stiffness[j], damping[j], effort[j] = control.FINGER_STIFFNESS, control.FINGER_DAMPING, control.FINGER_MAX_FORCE
    robot.set_dof_gains(stiffness, damping)
    robot.set_dof_max_efforts(effort)
    robot.set_dof_max_velocities(speed)
    robot.set_link_enabled_gravities(False)
    return robot, np.array([names.index(j) for j in reference_joints])
