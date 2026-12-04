"""RTX review renders of a harness simulator snapshot, on Isaac Sim 6.

Stands in for the harness script of the same name: the Isaac Sim 5.1 renderer that script expects does not
start on every GPU/driver, while its PhysX checks do. Same arguments, views, lighting and report.
"""
import argparse
import os
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("usd")
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--resolution", type=int, default=640)
parser.add_argument("--viz")      # accepted for compatibility with the harness call; unused
parser.add_argument("--device")
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb
import numpy as np
import omni.replicator.core as rep
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
from real2sim_harness.artifacts import atomic_json, sha256_file
from real2sim_harness.usd_review import inspection_focus

VIEWS = (("front", (1.1, 1.6, 0.7)), ("side", (-1.5, 0.6, 0.6)), ("top", (0.15, 0.3, 2.0)))


def look_at(eye, target):
    """Camera-to-world matrix (USD cameras look along -Z with +Y up) for a Z-up world."""
    back = eye - target
    back /= np.linalg.norm(back)
    right = np.cross((0.0, 0.0, 1.0), back)
    right /= np.linalg.norm(right)
    up = np.cross(back, right)
    m = np.eye(4)
    m[0, :3], m[1, :3], m[2, :3], m[3, :3] = right, up, back, eye
    return Gf.Matrix4d(*m.flatten().tolist())


def main():
    args.output.mkdir(parents=True, exist_ok=True)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    source_root = Usd.Stage.Open(args.usd).GetDefaultPrim()
    root = UsdGeom.Xform.Define(stage, "/World/Imported").GetPrim()
    root.GetReferences().AddReference(args.usd, source_root.GetPath() if source_root else Sdf.Path("/World"))
    for prim in Usd.PrimRange(root):       # a still picture of the final state: nothing may move
        if prim.IsA(UsdPhysics.Joint):
            UsdPhysics.Joint(prim).CreateJointEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            UsdPhysics.RigidBodyAPI(prim).CreateRigidBodyEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)
        if prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            prim.RemoveAPI(UsdPhysics.ArticulationRootAPI)

    focus = inspection_focus(stage, "/World/Imported")
    box = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]).ComputeWorldBound(focus).ComputeAlignedRange()
    low, high = np.asarray(box.GetMin()), np.asarray(box.GetMax())
    center = (low + high) * 0.5
    radius = max(float(np.linalg.norm(high - low)) * 0.5, 0.05)
    if not np.isfinite(center).all() or radius > 100:
        raise ValueError("Cannot fit a camera to the visible asset bounds")

    floor = UsdGeom.Cube.Define(stage, "/World/InspectionFloor")
    floor.AddTranslateOp().Set(Gf.Vec3d(float(center[0]), float(center[1]), float(low[2] - 0.012)))
    floor.AddScaleOp().Set(Gf.Vec3d(radius * 15, radius * 15, 0.01))
    material = UsdShade.Material.Define(stage, "/World/InspectionFloorMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/InspectionFloorMaterial/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.18, 0.20, 0.23))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.85)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(floor.GetPrim()).Bind(material)

    dome = UsdLux.DomeLight.Define(stage, "/World/InspectionLight")
    dome.CreateIntensityAttr(350.0)
    dome.CreateColorAttr(Gf.Vec3f(0.9, 0.94, 1.0))
    key = UsdLux.DistantLight.Define(stage, "/World/InspectionKey")
    key.CreateIntensityAttr(1800.0)
    key.CreateAngleAttr(0.5)
    key.AddOrientOp().Set(Gf.Quatf(0.894, 0.31, -0.25, -0.2))

    camera = UsdGeom.Camera.Define(stage, "/World/InspectionCamera")
    camera.CreateFocalLengthAttr(38.0)
    camera.CreateHorizontalApertureAttr(36.0)
    camera.CreateVerticalApertureAttr(36.0)
    camera.CreateClippingRangeAttr(Gf.Vec2f(0.001, 1000.0))
    pose = camera.AddTransformOp()

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 16)
    settings.set("/rtx/pathtracing/totalSpp", 128)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    product = rep.create.render_product("/World/InspectionCamera", (args.resolution, args.resolution))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    rgb.attach(product)

    records = []
    for name, direction in VIEWS:
        direction = np.asarray(direction)
        pose.Set(look_at(center + direction / np.linalg.norm(direction) * radius * 3.3, center))
        for _ in range(16):
            rep.orchestrator.step(rt_subframes=8)
        pixels = np.asarray(rgb.get_data())[..., :3]
        variation = float(pixels.std())
        if variation < 2:
            raise RuntimeError(f"RTX camera produced a flat image for {name}")
        output = args.output / f"{name}.png"
        Image.fromarray(pixels).save(output)
        records.append({"view": name, "file": output.name, "pixel_std": variation})
        print(f"ISAAC_RTX_VIEW {name} {output}", flush=True)
    atomic_json(args.output / "render_report.json", {
        "ok": True, "renderer": "Isaac Sim RTX", "usd_sha256": sha256_file(Path(args.usd)),
        "source_usd": args.usd, "focus_bounds": {"min": low.tolist(), "max": high.tolist()},
        "focus_prim": str(focus.GetPath()), "views": records,
    })


if __name__ == "__main__":
    try:
        main()
    except Exception:      # Kit would otherwise swallow the error and exit 0
        traceback.print_exc()
        os._exit(1)
    app.close()
