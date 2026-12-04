"""Load the exported environment in Isaac Sim 6.1: path-traced renders through the calibrated cameras and a
collision check (a small cube dropped on the desk must come to rest on the layout's table plane).

    OMNI_KIT_ACCEPT_EULA=YES $GRIND_ISAACSIM6_PYTHON scenes/bimanual-yam/004248/environment/isaac_check.py \
        runs/scenes/bimanual-yam-004248/environment/environment.usda --compare .../work/compare.json --output DIR
"""
import argparse
import json
import os
import traceback
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("usd")
parser.add_argument("--compare", type=Path, required=True)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--views", default="head_0000,left_0000,right_0000,left_0770")
parser.add_argument("--table-z", type=float, default=0.0326)
parser.add_argument("--light-scale", type=float, default=1.0)
args = parser.parse_args()

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

CUBE = 0.04


def main():
    args.output.mkdir(parents=True, exist_ok=True)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
    root.GetReferences().AddReference(str(Path(args.usd).resolve()))
    colliders = [p.GetPath().pathString for p in Usd.PrimRange(root) if p.HasAPI(UsdPhysics.CollisionAPI)]
    lights = [p for p in Usd.PrimRange(root) if p.IsA(UsdLux.RectLight) or p.IsA(UsdLux.DomeLight)]
    if not colliders or not lights:
        raise RuntimeError(f"environment has {len(colliders)} colliders and {len(lights)} lights")
    if args.light_scale != 1.0:
        for p in lights:
            attr = p.GetAttribute("inputs:intensity")
            attr.Set(attr.Get() * args.light_scale)

    # physics: a cube dropped on the desk
    scene = UsdPhysics.Scene.Define(stage, "/World/PhysicsScene")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    drops = {"desk_centre": (0.45, -0.05), "desk_right": (0.30, -0.80), "desk_front": (0.12, -0.20)}
    for name, (x, y) in drops.items():
        cube = UsdGeom.Cube.Define(stage, f"/World/Drop_{name}")
        cube.CreateSizeAttr(CUBE)
        cube.AddTranslateOp().Set(Gf.Vec3d(x, y, args.table_z + 0.06))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(0.05)
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(150):
        app.update()
    rest = {}
    for name in drops:
        prim = stage.GetPrimAtPath(f"/World/Drop_{name}")
        z = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()).ExtractTranslation()[2]
        rest[name] = float(z - CUBE / 2)
    timeline.stop()
    for name in drops:
        stage.RemovePrim(f"/World/Drop_{name}")
    print("ISAAC_REST_HEIGHTS", json.dumps(rest), flush=True)
    worst = max(abs(z - args.table_z) for z in rest.values())
    if worst > 0.002:
        raise RuntimeError(f"cubes rest {worst * 1000:.1f} mm off the table plane: {rest}")

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 16)
    settings.set("/rtx/pathtracing/totalSpp", 256)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/post/tonemap/op", 1)                 # linear: no filmic curve between the scene and the comparison
    settings.set("/rtx/post/histogram/enabled", False)      # no auto exposure

    data = json.loads(args.compare.read_text())
    records = []
    for view in data["views"]:
        if view["name"] not in args.views.split(","):
            continue
        cam = view["camera"]
        path = f"/World/Cam_{view['name']}"
        camera = UsdGeom.Camera.Define(stage, path)
        camera.CreateHorizontalApertureAttr(36.0)
        camera.CreateVerticalApertureAttr(36.0 * cam["height"] / cam["width"])
        camera.CreateFocalLengthAttr(cam["fx"] / cam["width"] * 36.0)
        camera.CreateClippingRangeAttr(Gf.Vec2f(0.01, 100.0))
        T = np.array(cam["T_station_cam"]) @ np.diag([1.0, -1.0, -1.0, 1.0])      # optical frame -> USD camera (-Z fwd, +Y up)
        camera.AddTransformOp().Set(Gf.Matrix4d(*T.T.flatten().tolist()))
        product = rep.create.render_product(path, (cam["width"], cam["height"]))
        rgb = rep.AnnotatorRegistry.get_annotator("rgb")
        rgb.attach(product)
        for _ in range(20):
            rep.orchestrator.step(rt_subframes=8)
        pixels = np.asarray(rgb.get_data())[..., :3]
        if float(pixels.std()) < 2:
            raise RuntimeError(f"flat image for {view['name']}")
        out = args.output / f"{view['name']}.png"
        Image.fromarray(pixels).save(out)
        rgb.detach()
        product.destroy()
        records.append(dict(view=view["name"], file=out.name, mean_rgb=pixels.reshape(-1, 3).mean(0).round(1).tolist()))
        print("ISAAC_VIEW", out, flush=True)
    (args.output / "isaac_report.json").write_text(json.dumps(dict(
        ok=True, usd=str(args.usd), colliders=colliders, lights=[p.GetPath().pathString for p in lights],
        rest_heights=rest, table_z=args.table_z, light_scale=args.light_scale, views=records), indent=1))


if __name__ == "__main__":
    try:
        main()
    except Exception:      # Kit would otherwise swallow the error and exit 0
        traceback.print_exc()
        os._exit(1)
    app.close()
