"""The exported environment in Isaac Sim 6.1: path-traced renders through the calibrated cameras, a light-scale
calibration for RTX, and a physics check of the static colliders.

    OMNI_KIT_ACCEPT_EULA=YES <isaac python> isaac_render.py [--calibrate] [view ...]

Renders runs/scenes/bimanual-yam-000826/environment/renders/isaac_<view>.png (environment only, no robot) and the
table mask of head_000.  --calibrate measures the factor between the lights as Blender exported them and what
RTX needs for the recorded table brightness, and writes it to measure/isaac.json (build_scene.py applies it at the
next export).  Always drops a 4 cm cube on the table and on the floor and reports where they come to rest.
"""
import json
import os
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[4]
OUT = ROOT / "runs/scenes/bimanual-yam-000826/environment"
WORK = OUT / "work"
args = sys.argv[1:]

from isaacsim import SimulationApp

app = SimulationApp({"headless": True})

import carb
import numpy as np
import omni.replicator.core as rep
import omni.timeline
import omni.usd
from isaacsim.core.experimental.utils.semantics import add_labels
from PIL import Image
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics

CV_TO_USD = np.diag([1.0, -1.0, -1.0, 1.0])
APERTURE = 20.955


def add_camera(stage, path, k):
    prim = UsdGeom.Camera.Define(stage, path)
    prim.CreateHorizontalApertureAttr(APERTURE)
    prim.CreateVerticalApertureAttr(APERTURE * k["height"] / k["width"])
    prim.CreateFocalLengthAttr(k["fx"] * APERTURE / k["width"])
    prim.CreateClippingRangeAttr(Gf.Vec2f(0.01, 30.0))
    prim.AddTransformOp().Set(Gf.Matrix4d(*(np.array(k["T_station_cam"]) @ CV_TO_USD).T.flatten().tolist()))


def linear(srgb):
    c = srgb / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def main():
    views = json.loads((WORK / "views.json").read_text())
    wanted = [a for a in args if not a.startswith("--")] or list(views)
    stage = omni.usd.get_context().get_stage()
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    usd = OUT / "environment.usda"
    env = UsdGeom.Xform.Define(stage, "/World/Environment").GetPrim()
    env.GetReferences().AddReference(str(usd))
    scene = UsdPhysics.Scene.Define(stage, "/World/physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0, 0, -1))
    scene.CreateGravityMagnitudeAttr(9.81)
    colliders = [str(p.GetPath()) for p in Usd.PrimRange(env) if p.HasAPI(UsdPhysics.CollisionAPI)]
    lights = [p for p in Usd.PrimRange(env) if p.IsA(UsdLux.RectLight)]
    table = [p for p in Usd.PrimRange(env) if p.GetName() == "table_top" and p.IsA(UsdGeom.Xform)]
    if len(colliders) < 8 or len(lights) < 4 or len(table) != 1:
        raise RuntimeError(f"environment incomplete in Isaac Sim: {len(colliders)} colliders, {len(lights)} lights, {len(table)} table")
    add_labels(table[0], labels=["table"], taxonomy="class")

    settings = carb.settings.get_settings()
    settings.set("/rtx/rendermode", "PathTracing")
    settings.set("/rtx/pathtracing/spp", 64)
    settings.set("/rtx/pathtracing/totalSpp", 64)
    settings.set("/rtx/pathtracing/optixDenoiser/enabled", True)
    settings.set("/rtx/post/histogram/enabled", False)            # no auto exposure
    settings.set("/rtx/post/tonemap/op", 1)                       # linear: the comparison needs a plain sRGB encode
    annot, masks = {}, None
    for key in wanted:
        add_camera(stage, f"/World/cameras/{key}", views[key]["camera"])
        product = rep.create.render_product(f"/World/cameras/{key}", (views[key]["camera"]["width"], views[key]["camera"]["height"]))
        annot[key] = rep.AnnotatorRegistry.get_annotator("rgb")
        annot[key].attach(product)
        if key == "head_000":
            masks = rep.AnnotatorRegistry.get_annotator("semantic_segmentation", init_params={"colorize": False})
            masks.attach(product)

    nudge = [1.0]

    def capture():
        # The path tracer stops at totalSpp and then shows that image until the scene changes: without a change after
        # the assets have loaded it keeps the black first frames.  A 1e-6 change of one light restarts it.
        nudge[0] = 1.0 / nudge[0] if nudge[0] != 1.0 else 1.000001
        attr = UsdLux.RectLight(lights[0]).GetIntensityAttr()
        attr.Set(attr.Get() * nudge[0])
        for _ in range(10):
            rep.orchestrator.step(rt_subframes=4, delta_time=0.0)
        return {key: np.ascontiguousarray(np.asarray(a.get_data())[..., :3]) for key, a in annot.items()}

    for _ in range(40):                      # materials and textures load over the first frames
        app.update()
    capture()
    images = capture()
    report = dict(usd=str(usd.relative_to(ROOT)), colliders=len(colliders), rect_lights=len(lights))
    if "--calibrate" in args:
        real = np.asarray(Image.open(WORK / "real_head_000.png").convert("RGB")).astype(float)
        window = (slice(110, 185), slice(130, 500))               # bare far part of the table in the head view
        scale_file = HERE / "isaac.json"       # the USD on disk already carries this factor (build_scene.export_usd)
        scale = json.loads(scale_file.read_text())["light_scale"] if scale_file.exists() else 1.0
        for round_ in range(12):
            shown = images["head_000"][window].astype(float)
            ratio = float(linear(real[window]).mean() / max(linear(shown).mean(), 1e-6))
            if (shown >= 254).mean() > 0.02:
                ratio = 0.3                                       # clipped: the mean says nothing, step down
            ratio = float(np.clip(ratio, 0.1, 10.0))
            print(f"ISAAC_CALIBRATION round {round_}: real/render = {ratio:.3f}, scale so far {scale:.1f}", flush=True)
            if abs(ratio - 1) < 0.02:
                break
            scale *= ratio
            for p in lights:
                attr = UsdLux.RectLight(p).GetIntensityAttr()
                attr.Set(attr.Get() * ratio)
            images = capture()
        scale_file.write_text(json.dumps(dict(light_scale=scale, note="RTX RectLight intensity = Blender-exported intensity x light_scale"), indent=1))
        report["light_scale"] = scale
    renders = OUT / "renders"
    renders.mkdir(exist_ok=True)
    for key, image in images.items():
        if image.std() < 2:
            raise RuntimeError(f"RTX produced a flat image for {key}")
        Image.fromarray(image).save(renders / f"isaac_{key}.png")
        print("ISAAC_VIEW", renders / f"isaac_{key}.png", flush=True)
    if masks is not None:
        data = masks.get_data()
        ids = [int(i) for i, classes in data["info"]["idToLabels"].items() if "table" in classes.values()]
        Image.fromarray((np.isin(data["data"], ids) * 255).astype(np.uint8)).save(renders / "isaac_head_000_table_mask.png")

    # physics: cubes dropped on the table and on the floor must come to rest on the layout's planes
    layout = json.loads((OUT.parent / "layout.json").read_text())
    table_z = layout["table"]["plane"]["height"]
    drops = {"on_table": (0.40, -0.25, table_z + 0.10), "on_table_near_far_left_corner": (0.66, 0.24, table_z + 0.10),
             "on_floor": (1.0, -0.9, -0.5), "past_table_edge": (0.75, -0.25, table_z + 0.10)}
    for name, position in drops.items():
        cube = UsdGeom.Cube.Define(stage, f"/World/drops/{name}")
        cube.CreateSizeAttr(0.04)
        cube.AddTranslateOp().Set(Gf.Vec3d(*position))
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.MassAPI.Apply(cube.GetPrim()).CreateMassAttr(0.05)
    settings.set("/physics/fabricEnabled", False) if hasattr(settings, "set") else None
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    for _ in range(240):
        app.update()
    rest = {}
    for name in drops:
        m = UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/drops/{name}")).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        rest[name] = [round(float(v), 4) for v in m.ExtractTranslation()]
    timeline.stop()
    report["drop_rest_positions"] = rest
    report["table_top_from_cube_m"] = round(rest["on_table"][2] - 0.02, 4)
    report["table_plane_layout_m"] = table_z
    report["floor_from_cube_m"] = round(rest["on_floor"][2] - 0.02, 4)
    ok = abs(rest["on_table"][2] - 0.02 - table_z) < 0.002 and abs(rest["on_table_near_far_left_corner"][2] - 0.02 - table_z) < 0.002 \
        and abs(rest["on_floor"][2] - 0.02 + 0.65) < 0.003 and rest["past_table_edge"][2] < -0.5
    report["physics_ok"] = bool(ok)
    (OUT / "isaac_report.json").write_text(json.dumps(report, indent=1))
    print("ISAAC_REPORT", json.dumps(report), flush=True)
    if not ok:
        raise RuntimeError("static colliders do not hold the test cubes where the layout says")


if __name__ == "__main__":
    try:
        main()
    except Exception:      # Kit would otherwise swallow the error and exit 0
        traceback.print_exc()
        os._exit(1)
    app.close()
