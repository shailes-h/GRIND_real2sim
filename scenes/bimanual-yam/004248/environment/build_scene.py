"""Environment of episode bimanual-yam/004248 as a Blender scene (metres, Z up, STATION frame = left arm base).

    blender -b --python scenes/bimanual-yam/004248/environment/build_scene.py -- \
        --textures runs/scenes/bimanual-yam-004248/environment/textures \
        --usd runs/scenes/bimanual-yam-004248/environment/environment.usda \
        [--blend out.blend] [--compare runs/.../work/compare.json --renders DIR] [--calibration runs/calib/.../head.json]

What is measured and what is assumed (see params.json for the numbers):

  desk top      plane z from layout.json (fingertip contact).  Back edge (junction with the upstand) from the head
                camera: a line x = back_x0 + slope * y (2 deg off the station axes).  Front edge from three left wrist
                frames (720-770) that look over it: 0.83 m in front of the back edge, +-2 cm.  Left/right ends are
                NOT seen by any camera: the slab is simply long (y_min..y_max).  Thickness assumed.
  upstand       wood panel behind the desk carrying the wall plates; height from the plates' known size (86 mm).
  rail          dark red-brown rail on top of the upstand (seen in both wrist cameras), then a brown wall face.
  plates        four UK plates (86x86, 86x86, 146x86, 146x86); positions from wrist frames with the plate size as
                the scale and the head-camera wall line as the depth.
  box, fork     cardboard box and fork/sticks left of the head view: placed from left wrist frames 0-50, sizes guessed.
  arm rig       the arm bases stand 33 mm below the desk top, directly in front of its front edge: left wrist frames
                720-770 show aluminium profile and black parts below the edge there.  Modelled as a profile beam with
                a mounting plate under each base (shape assumed; plate heights follow the calibrated base heights).
  room          floor, ceiling and the other walls are never seen: neutral shell so that renders have no holes.
  lights        ceiling panels where the specular highlights on the desk (wrist frames) point, plus a dim fill.
"""
import json
import math
import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]


def args():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--textures", type=Path, required=True)
    ap.add_argument("--usd", type=Path)
    ap.add_argument("--blend", type=Path)
    ap.add_argument("--compare", type=Path)
    ap.add_argument("--renders", type=Path)
    ap.add_argument("--views", default="")
    ap.add_argument("--calibration", type=Path, default=ROOT / "runs/calib/bimanual-yam-004248/head.json")
    ap.add_argument("--samples", type=int, default=128)
    ap.add_argument("--flat-desk", action="store_true", help="grey desk instead of the texture (lighting studies)")
    ap.add_argument("--no-robot", action="store_true")
    return ap.parse_args(sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else [])


# ---------------------------------------------------------------- materials

def principled(name, color=(0.8, 0.8, 0.8), roughness=0.5, metallic=0.0, image=None, coat=0.0, specular=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1.0)
    b.inputs["Roughness"].default_value = roughness
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Specular IOR Level"].default_value = specular
    if coat:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.15
    if image is not None:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(str(image))
        t.extension = "EXTEND"
        m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


# ---------------------------------------------------------------- geometry

def box(name, lo, hi, material, frame=None, uv=None, collection=None):
    """Axis-aligned box lo..hi in `frame` (4x4, default station).  uv: function world (x, y, z) -> (u, v)."""
    lo, hi = Vector(lo), Vector(hi)
    v = [Vector((x, y, z)) for x in (lo.x, hi.x) for y in (lo.y, hi.y) for z in (lo.z, hi.z)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    mesh = bpy.data.meshes.new(name)
    M = frame or Matrix.Identity(4)
    mesh.from_pydata([M @ p for p in v], [], f)
    mesh.update()
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        p = mesh.vertices[loop.vertex_index].co
        layer.data[loop.index].uv = uv(p) if uv else (0.0, 0.0)
    ob = bpy.data.objects.new(name, mesh)
    ob.data.materials.append(material)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def quad(name, corners, material, uvs=((0, 0), (1, 0), (1, 1), (0, 1)), collection=None):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([Vector(c) for c in corners], [], [(0, 1, 2, 3)])
    mesh.update()
    layer = mesh.uv_layers.new(name="UVMap")
    for loop in mesh.loops:
        layer.data[loop.index].uv = uvs[loop.vertex_index]
    ob = bpy.data.objects.new(name, mesh)
    ob.data.materials.append(material)
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def area_light(name, location, size, watts, color=(1.0, 1.0, 1.0), collection=None):
    light = bpy.data.lights.new(name, "AREA")
    light.shape = "RECTANGLE"
    light.size, light.size_y = size
    light.energy = watts
    light.color = color
    ob = bpy.data.objects.new(name, light)
    ob.location = location                       # an area light shines along its -Z: straight down
    (collection or bpy.context.scene.collection).objects.link(ob)
    return ob


def build_scene(P, textures, right_base_offset=(0.0, 0.0, 0.0), flat_desk=False):
    """Create the environment in the current Blender scene.  Returns {object name: role} where role is
    "collider" (static collision in the simulator) or "visual"."""
    scene = bpy.context.scene
    env = bpy.data.collections.new("Environment")
    scene.collection.children.link(env)
    roles = {}
    D, U, R, T = P["desk"], P["upstand"], P["rail"], P["texture"]
    yaw = math.atan(D["slope"])
    # desk frame: origin on the back edge at station y = 0, +X towards the wall, +Y along the desk
    desk = Matrix.Translation((D["back_x0"], 0.0, 0.0)) @ Matrix.Rotation(-yaw, 4, "Z")
    top, floor_z, ceil_z = D["top_z"], D["top_z"] - P["room"]["desk_height"], P["room"]["ceiling_z"]

    def desk_uv(p):                               # station (x, y) -> desk_top.png
        return ((T["y1"] - p.y) / (T["y1"] - T["y0"]), (p.x - T["x0"]) / (T["x1"] - T["x0"]))

    def wood_uv_vertical(p):                      # vertical wood faces: grain along the desk, any patch of the texture
        return ((T["y1"] - p.y) / (T["y1"] - T["y0"]), 0.45 + (p.z - top) / (T["x1"] - T["x0"]))

    wood = principled("DeskWood", P["colors"]["desk_flat"], P["desk_roughness"], coat=P["desk_coat"],
                      image=None if flat_desk else textures / "desk_top.png")
    rail_m = principled("RailWood", P["colors"]["rail"], 0.45)
    wall_m = principled("WallAboveRail", P["colors"]["wall"], 0.85)
    shell_m = principled("RoomShell", P["colors"]["shell"], 0.9)
    floor_m = principled("Floor", P["colors"]["floor"], 0.9)
    card_m = principled("Cardboard", P["colors"]["cardboard"], 0.8)
    alu_m = principled("Aluminium", (0.78, 0.78, 0.80), 0.35, metallic=1.0)
    black_m = principled("BlackPlastic", (0.02, 0.02, 0.02), 0.5)
    steel_m = principled("Steel", (0.6, 0.6, 0.62), 0.3, metallic=1.0)
    white_m = principled("WhitePlastic", (0.80, 0.80, 0.78), 0.35)

    # desk
    ob = box("DeskTop", (-D["depth"], D["y_min"], top - D["thickness"]), (0.0, D["y_max"], top), wood, desk, desk_uv, env)
    roles[ob.name] = "collider"
    for name, y in (("DeskEndLeft", D["y_max"] - D["thickness"]), ("DeskEndRight", D["y_min"])):       # assumed supports
        ob = box(name, (-D["depth"] + 0.02, y, floor_z), (0.0, y + D["thickness"], top - D["thickness"]), wood, desk,
                 wood_uv_vertical, env)
        roles[ob.name] = "visual"

    # upstand, rail, wall behind
    ob = box("Upstand", (0.0, D["y_min"], top - D["thickness"]), (U["thickness"], D["y_max"], U["top_z"]), wood, desk,
             wood_uv_vertical, env)
    roles[ob.name] = "collider"
    ob = box("Rail", (-R["proud"], D["y_min"], R["z0"]), (U["thickness"], D["y_max"], R["z1"]), rail_m, desk, None, env)
    roles[ob.name] = "collider"
    room = P["room"]
    ob = box("WallBehindDesk", (U["thickness"], room["y_min"], floor_z), (U["thickness"] + 0.1, room["y_max"], ceil_z),
             wall_m, desk, None, env)
    roles[ob.name] = "collider"

    # wall plates: thin boxes, the photographed face on the front (-X of the desk frame)
    for p in P["plates"]:
        z0, z1 = P["plate_z"] - p["h"] / 2, P["plate_z"] + p["h"] / 2
        y0, y1 = p["y"] - p["w"] / 2, p["y"] + p["w"] / 2          # along the desk; station y to first order
        d = P["plate_depth"]
        ob = box("Plate_" + p["name"], (-d, y0, z0), (0.0, y1, z1), white_m, desk, None, env)
        roles[ob.name] = "visual"
        face = principled("PlateFace_" + p["name"], roughness=0.35, image=textures / f"plate_{p['name']}.png")
        c = [desk @ Vector((-d - 0.0004, y, z)) for y, z in ((y1, z0), (y0, z0), (y0, z1), (y1, z1))]   # image left = +y
        ob = quad("PlateFace_" + p["name"], c, face, collection=env)
        roles[ob.name] = "visual"

    # cardboard box and cutlery left of the head view
    B = P["box"]
    bf = Matrix.Translation((B["corner"][0], B["corner"][1], top)) @ Matrix.Rotation(math.radians(B["yaw_deg"]), 4, "Z")
    ob = box("CardboardBox", (0, 0, 0), B["size"], card_m, bf, None, env)
    roles[ob.name] = "collider"
    F = P["fork"]
    a, b = Vector((*F["tip"], 0)), Vector((*F["handle_end"], 0))
    axis = (b - a).normalized()
    ff = Matrix.Translation((a.x, a.y, top)) @ Matrix.Rotation(math.atan2(axis.y, axis.x), 4, "Z")
    L = (b - a).length
    for i in range(4):                                                              # tines
        ob = box(f"ForkTine{i}", (0, -0.011 + i * 0.0062, 0.001), (0.045, -0.0085 + i * 0.0062, 0.003), steel_m, ff, None, env)
        roles[ob.name] = "visual"
    ob = box("ForkNeck", (0.045, -0.011, 0.001), (0.065, 0.0105, 0.003), steel_m, ff, None, env)
    roles[ob.name] = "visual"
    ob = box("ForkShaft", (0.065, -0.004, 0.001), (L * 0.55, 0.004, 0.004), steel_m, ff, None, env)
    roles[ob.name] = "visual"
    ob = box("ForkHandle", (L * 0.55, -0.007, 0.0), (L, 0.007, 0.010), white_m, ff, None, env)
    roles[ob.name] = "visual"
    S = P["sticks"]
    a, b = Vector((*S["tip"], 0)), Vector((*S["end"], 0))
    sf = Matrix.Translation((a.x, a.y, top)) @ Matrix.Rotation(math.atan2((b - a).y, (b - a).x), 4, "Z")
    for i, off in enumerate((-0.007, 0.004)):
        ob = box(f"Stick{i}", (0, off, 0.0), ((b - a).length, off + 0.006, 0.006), black_m, sf, None, env)
        roles[ob.name] = "visual"

    # arm rig in front of the desk (shape assumed)
    G = P["rig"]
    bases = {"Left": Vector((0.0, 0.0, 0.0)), "Right": Vector((0.0, -0.61, 0.0)) + Vector(right_base_offset)}
    beam_top = min(b.z for b in bases.values()) - G["plate"]
    for name, b in bases.items():
        ob = box(f"RigPlate{name}", (b.x - 0.045, b.y - 0.11, beam_top), (b.x + 0.036, b.y + 0.11, b.z), black_m, None, None, env)
        roles[ob.name] = "collider"
    x0, x1 = -0.045, 0.030
    ob = box("RigBeam", (x0, G["y_min"], beam_top - G["profile"]), (x1, G["y_max"], beam_top), alu_m, None, None, env)
    roles[ob.name] = "collider"
    for i, y in enumerate((G["y_min"], G["y_max"] - G["profile"])):
        ob = box(f"RigPost{i}", (x0, y, floor_z), (x0 + G["profile"], y + G["profile"], beam_top - G["profile"]), alu_m, None, None, env)
        roles[ob.name] = "visual"

    # room shell (never seen)
    ob = box("Floor", (room["x_min"], room["y_min"], floor_z - 0.05), (D["back_x0"] + 0.3, room["y_max"], floor_z), floor_m, None, None, env)
    roles[ob.name] = "collider"
    ob = box("Ceiling", (room["x_min"], room["y_min"], ceil_z), (D["back_x0"] + 0.3, room["y_max"], ceil_z + 0.05), shell_m, None, None, env)
    roles[ob.name] = "visual"
    ob = box("WallOpposite", (room["x_min"] - 0.05, room["y_min"], floor_z), (room["x_min"], room["y_max"], ceil_z), shell_m, None, None, env)
    roles[ob.name] = "visual"
    ob = box("WallLeft", (room["x_min"], room["y_max"], floor_z), (D["back_x0"] + 0.3, room["y_max"] + 0.05, ceil_z), shell_m, None, None, env)
    roles[ob.name] = "visual"
    ob = box("WallRight", (room["x_min"], room["y_min"] - 0.05, floor_z), (D["back_x0"] + 0.3, room["y_min"], ceil_z), shell_m, None, None, env)
    roles[ob.name] = "visual"

    # lights
    lights = bpy.data.collections.new("Lights")
    scene.collection.children.link(lights)
    for i, l in enumerate(P["lights"]["panels"]):
        area_light(f"CeilingPanel{i}", (l["x"], l["y"], ceil_z - 0.02), l["size"], l["watts"], P["lights"]["color"], lights)
    world = bpy.data.worlds.new("Fill")
    world.use_nodes = True
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*P["lights"]["fill_color"], 1.0)
    bg.inputs["Strength"].default_value = P["lights"]["fill_strength"]
    scene.world = world
    return roles


# ---------------------------------------------------------------- comparison renders

def camera_object(cam, name):
    """OpenCV pinhole (dict from grind.calib.camera.Camera.to_dict) -> Blender camera."""
    data = bpy.data.cameras.new(name)
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = cam["fx"] / cam["width"] * 36.0
    data.shift_x = -(cam["cx"] - (cam["width"] - 1) / 2) / cam["width"]
    data.shift_y = (cam["cy"] - (cam["height"] - 1) / 2) / cam["width"]
    data.clip_start, data.clip_end = 0.01, 50.0
    ob = bpy.data.objects.new(name, data)
    T = Matrix(cam["T_station_cam"])
    ob.matrix_world = T @ Matrix.Diagonal((1.0, -1.0, -1.0, 1.0))        # optical (x right, y down, z fwd) -> Blender camera
    bpy.context.scene.collection.objects.link(ob)
    return ob


def import_glb(path, name):
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=str(path))
    new = [o for o in bpy.data.objects if o not in before]
    root = bpy.data.objects.new(name, None)
    bpy.context.scene.collection.objects.link(root)
    for o in new:
        if o.parent is None:
            o.parent = root
    return root, new


def render_views(compare, out_dir, samples, only, no_robot):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    prefs.compute_device_type = "OPTIX"
    prefs.get_devices()
    for d in prefs.devices:
        d.use = d.type == "OPTIX"
    scene.cycles.device = "GPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    out_dir.mkdir(parents=True, exist_ok=True)
    data = json.loads(compare.read_text())
    light = principled("RobotLight", (0.75, 0.75, 0.75), 0.4)
    dark = principled("RobotDark", (0.015, 0.015, 0.015), 0.45)
    objects = {}
    for o in data["objects"]:
        objects[o["name"]] = (import_glb(ROOT / o["glb"], "Object_" + o["name"])[0], o)
    for view in data["views"]:
        if only and view["name"] not in only:
            continue
        cam = view["camera"]
        scene.render.resolution_x, scene.render.resolution_y = cam["width"], cam["height"]
        scene.camera = camera_object(cam, "Cam_" + view["name"])
        for root, o in objects.values():
            moved = o["moved_frame"] if o["moved_frame"] is not None else 10 ** 9
            pose = o["initial"] if view["frame"] < moved else o["final"]
            root.rotation_mode = "QUATERNION"
            root.location, root.rotation_quaternion = pose["position"], pose["quaternion_wxyz"]
        robot = None
        if not no_robot:
            robot, parts = import_glb(ROOT / view["robot"], "Robot")
            for p in parts:
                if p.type == "MESH":
                    p.data.materials.clear()
                    p.data.materials.append(light if "light_" in p.name else dark)
        scene.render.filepath = str(out_dir / f"{view['name']}.png")
        bpy.ops.render.render(write_still=True)
        if robot is not None:
            for p in parts + [robot]:
                bpy.data.objects.remove(p, do_unlink=True)
        print("RENDERED", scene.render.filepath, flush=True)


def export_usd(path, roles, P):
    """USD of the Environment and Lights collections, then physics and lights authored with pxr (Blender's exporter
    writes neither collision nor lights an RTX renderer reads the same way)."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.object.select_all(action="DESELECT")
    for ob in bpy.data.collections["Environment"].all_objects:
        ob.select_set(True)
    bpy.ops.wm.usd_export(filepath=str(path), selected_objects_only=True, export_materials=True, export_textures_mode="NEW",
                          relative_paths=True, root_prim_path="/Environment", convert_orientation=False,
                          export_lights=False, export_cameras=False, generate_preview_surface=True,
                          convert_world_material=False)
    stage = Usd.Stage.Open(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = stage.GetPrimAtPath("/Environment")
    stage.SetDefaultPrim(root)
    n = 0
    for prim in Usd.PrimRange(root):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        owner = prim.GetParent().GetName() if prim.GetParent().GetName() in roles else prim.GetName()
        if roles.get(owner) == "collider":
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")     # every collider is a box
            n += 1
    lights = UsdGeom.Scope.Define(stage, "/Environment/Lights")
    L = P["lights"]
    ceil_z = P["room"]["ceiling_z"]
    for i, l in enumerate(L["panels"]):
        light = UsdLux.RectLight.Define(stage, f"/Environment/Lights/CeilingPanel{i}")
        light.CreateWidthAttr(l["size"][0])
        light.CreateHeightAttr(l["size"][1])
        # Blender area light: `watts` of radiant power, emitted diffusely on one side -> radiance W / (pi * area) per
        # unit colour; UsdLux intensity is in nits for a white light.  `usd_nits_per_radiance` is calibrated by render.
        radiance = l["watts"] / (math.pi * l["size"][0] * l["size"][1])
        light.CreateIntensityAttr(radiance * L["usd_nits_per_radiance"])
        light.CreateColorAttr(Gf.Vec3f(*L["color"]))
        light.AddTranslateOp().Set(Gf.Vec3d(l["x"], l["y"], ceil_z - 0.02))       # a RectLight shines along its -Z
    dome = UsdLux.DomeLight.Define(stage, "/Environment/Lights/Fill")
    dome.CreateIntensityAttr(L["fill_strength"] * L["usd_dome_per_strength"])
    dome.CreateColorAttr(Gf.Vec3f(*L["fill_color"]))
    stage.GetRootLayer().Save()
    print(f"USD {path}: {n} collider meshes")


def main():
    a = args()
    P = json.loads((HERE / "params.json").read_text())
    offset = json.loads(a.calibration.read_text())["right_base_offset"] if a.calibration.exists() else (0, 0, 0)
    bpy.ops.wm.read_factory_settings(use_empty=True)
    roles = build_scene(P, a.textures.resolve(), offset, a.flat_desk)
    if a.usd:
        export_usd(a.usd.resolve(), roles, P)
    if a.blend:
        bpy.ops.wm.save_as_mainfile(filepath=str(a.blend.resolve()))
    if a.compare and a.renders:
        render_views(a.compare, a.renders, a.samples, set(filter(None, a.views.split(","))), a.no_robot)


if __name__ == "__main__":
    main()
