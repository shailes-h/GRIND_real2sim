"""Environment of bimanual-yam/000826 as a Blender scene: table, rail, floor, walls, door, trolley, lights.

Metres, Z up, station frame (= left arm base), so the result needs no transform next to the robot.

    blender -b --python scenes/bimanual-yam/000826/environment/build_scene.py -- [--usd] [--render] [--blend]

--usd     export runs/scenes/bimanual-yam-000826/environment/environment.usda (+ textures/) with static colliders
--render  render the comparison views listed in work/views.json (written by measure/export_views.py)
--blend   save environment.blend next to the USD

All measured numbers live in measure/room.py (with how each was obtained); the table height is the layout's plane,
the outline of the top is fitted to the recorded head view (measure/table_outline.json).

To rebuild everything from the episode (run the measure scripts from scenes/bimanual-yam/000826/environment/measure
with the harness python, this file with Blender, isaac_render.py with the Isaac Sim 6.1 python):
    table_outline.py, wrist_fix.py     table edges on the plane; right wrist camera correction (constant in common.py)
    table_texture.py, table_finish.py  rectified head mosaic -> textures/table_albedo.jpg
    floor_texture.py                   carpet tile map -> textures/floor.jpg
    export_views.py                    cameras, posed robot meshes and recorded frames of the comparison views
    build_scene.py -- --render head_000   (once, for the table mask the light fit uses)
    build_scene.py -- --basis ; fit_lights.py     one linear head render per light -> measure/lights.json
    build_scene.py -- --usd --blend --render ; compare.py
    isaac_render.py --calibrate ; build_scene.py -- --usd ; isaac_render.py ; compare.py isaac
"""
import json
import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Matrix, Vector

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
EPISODE = HERE.parent.name
OUT = ROOT / "runs/scenes" / f"bimanual-yam-{EPISODE}" / "environment"
WORK = OUT / "work"
sys.path.insert(0, str(HERE / "measure"))
import room  # noqa: E402

LAYOUT = json.loads((ROOT / "runs/scenes" / f"bimanual-yam-{EPISODE}" / "layout.json").read_text())
TABLE_Z = LAYOUT["table"]["plane"]["height"]
COLLIDERS = []          # names of the objects that become static colliders in the USD
# Ceiling fittings and ambient light: RGB power (Cycles watts) per fitting and RGB world radiance, fitted by
# measure/fit_lights.py so that the head-camera render reproduces the recorded brightness of the bare table.
LIGHTS_FILE = HERE / "measure/lights.json"
LIGHTING = json.loads(LIGHTS_FILE.read_text()) if LIGHTS_FILE.exists() else dict(lights=[[22.0] * 3] * len(room.LIGHTS), world=[0.1] * 3)


# ---------------------------------------------------------------------------------------------- helpers
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.scale_length = 1.0
    return scene


def material(name, colour=(0.8, 0.8, 0.8), roughness=0.6, metallic=0.0, image=None, emission=None, specular=0.5):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    bsdf = m.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*colour, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Specular IOR Level"].default_value = specular
    if image is not None:
        tex = m.node_tree.nodes.new("ShaderNodeTexImage")
        tex.image = bpy.data.images.load(str(image))
        tex.extension = "EXTEND"
        m.node_tree.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
    if emission is not None:
        bsdf.inputs["Emission Color"].default_value = (*emission[:3], 1.0)
        bsdf.inputs["Emission Strength"].default_value = emission[3]
    return m


def add_mesh(name, vertices, faces, mat, uvs=None, collider=False, smooth=False):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata([tuple(map(float, v)) for v in vertices], [], faces)
    mesh.update()
    if uvs is not None:
        layer = mesh.uv_layers.new(name="UVMap")
        for loop in mesh.loops:
            layer.data[loop.index].uv = uvs[loop.vertex_index]
    obj = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    bm = bmesh.new()
    bm.from_mesh(mesh)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        for p in mesh.polygons:
            p.use_smooth = True
    if collider:
        COLLIDERS.append(name)
    return obj


def prism(name, outline_xy, z0, z1, mat, uv=None, collider=False):
    """Vertical prism over a convex outline (N, 2). `uv(x, y)` maps the station position of a vertex to texture space."""
    n = len(outline_xy)
    verts = [(x, y, z0) for x, y in outline_xy] + [(x, y, z1) for x, y in outline_xy]
    faces = [tuple(range(n - 1, -1, -1)), tuple(range(n, 2 * n))] + [(k, (k + 1) % n, n + (k + 1) % n, n + k) for k in range(n)]
    uvs = [uv(x, y) for x, y, _ in verts] if uv else None
    return add_mesh(name, verts, faces, mat, uvs, collider)


def box(name, centre, size, mat, yaw=0.0, collider=False, rotation=None):
    """Box with half-extents size/2, rotated by `yaw` about z (or by a 3x3 `rotation`), centred on `centre`."""
    hx, hy, hz = np.asarray(size, float) / 2
    corners = np.array([[sx * hx, sy * hy, sz * hz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)])
    R = np.array(rotation) if rotation is not None else np.array(
        [[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    verts = corners @ R.T + np.asarray(centre, float)
    faces = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
    return add_mesh(name, verts, faces, mat, None, collider)


def tube(name, points, radius, mat, bevel_resolution=3):
    curve = bpy.data.curves.new(name, "CURVE")
    curve.dimensions = "3D"
    curve.bevel_depth = radius
    curve.bevel_resolution = bevel_resolution
    spline = curve.splines.new("POLY")
    spline.points.add(len(points) - 1)
    for p, q in zip(spline.points, points):
        p.co = (*map(float, q), 1.0)
    obj = bpy.data.objects.new(name, curve)
    bpy.context.scene.collection.objects.link(obj)
    obj.data.materials.append(mat)
    bpy.context.view_layer.objects.active = obj
    obj.select_set(True)
    bpy.ops.object.convert(target="MESH")
    obj.select_set(False)
    return obj


def cylinder(name, centre, radius, depth, mat, axis="Z"):
    bpy.ops.mesh.primitive_cylinder_add(vertices=24, radius=radius, depth=depth, location=tuple(map(float, centre)))
    obj = bpy.context.active_object
    obj.name = obj.data.name = name
    if axis == "X":
        obj.rotation_euler = (0, math.pi / 2, 0)
    elif axis == "Y":
        obj.rotation_euler = (math.pi / 2, 0, 0)
    elif isinstance(axis, (tuple, list, np.ndarray)):
        obj.rotation_euler = Vector((0, 0, 1)).rotation_difference(Vector(axis)).to_euler()
    bpy.ops.object.transform_apply(rotation=True)
    obj.data.materials.append(mat)
    obj.select_set(False)
    return obj


def texture_uv(extent):
    x0, x1, y0, y1 = extent
    return lambda x, y: ((y1 - y) / (y1 - y0), (x - x0) / (x1 - x0))


# ---------------------------------------------------------------------------------------------- the scene
def table_outline():
    """Corners of the top, counter-clockwise from above: edges fitted to the recorded head view (measure/table_outline.py)."""
    c = json.loads((HERE / "measure/table_outline.json").read_text())
    return np.array([c["near_left"], c["near_right"], c["far_right"], c["far_left"]])


def build_table():
    outline = table_outline()
    laminate = material("table_laminate", roughness=0.3, image=HERE / "textures/table_albedo.jpg")
    prism("table_top", outline, TABLE_Z - room.TABLE_THICKNESS, TABLE_Z, laminate, texture_uv(room.TABLE_TEXTURE_EXTENT), collider=True)
    steel = material("table_leg_grey", (0.55, 0.56, 0.57), roughness=0.45, metallic=0.6)
    centre = outline.mean(0)
    for k, corner in enumerate(outline):
        p = corner + (centre - corner) / np.abs(centre - corner) * (room.LEG["inset"] + room.LEG["size"] / 2)
        z0, z1 = room.FLOOR_Z, TABLE_Z - room.TABLE_THICKNESS
        box(f"table_leg_{k}", (p[0], p[1], (z0 + z1) / 2), (room.LEG["size"], room.LEG["size"], z1 - z0), steel, collider=True)
    black = material("rail_black", (0.015, 0.015, 0.017), roughness=0.45, metallic=0.3)
    (x0, x1), (y0, y1) = room.RAIL["x"], room.RAIL["y"]
    box("rail", ((x0 + x1) / 2, (y0 + y1) / 2, (TABLE_Z + room.RAIL["top_z"]) / 2), (x1 - x0, y1 - y0, room.RAIL["top_z"] - TABLE_Z),
        black, collider=True)


def build_room():
    poly = room.room_polygon()
    x0, x1, y0, y1 = room.FLOOR_TEXTURE_EXTENT
    carpet = material("carpet", roughness=0.95, image=HERE / "textures/floor.jpg", specular=0.1)
    slab = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    prism("floor", slab, room.FLOOR_Z - 0.05, room.FLOOR_Z, carpet, texture_uv(room.FLOOR_TEXTURE_EXTENT), collider=True)
    white = material("wall_white", (0.80, 0.86, 0.92), roughness=0.8)
    grey = material("wall_dark_grey", (0.115, 0.125, 0.135), roughness=0.7)
    neutral = material("wall_unseen", (0.55, 0.55, 0.55), roughness=0.9)
    ceiling = material("ceiling_unseen", (0.8, 0.8, 0.8), roughness=0.9)
    wall_materials = [white, neutral, neutral, neutral, grey]       # edges poly[k] -> poly[k + 1]
    names = ["wall_white", "wall_unseen_left", "wall_unseen_back", "wall_unseen_right", "wall_dark_grey"]
    centre = poly.mean(0)
    for k in range(len(poly)):
        a, b = poly[k], poly[(k + 1) % len(poly)]
        d = (b - a) / np.linalg.norm(b - a)
        n = np.array([-d[1], d[0]])
        if (centre - a) @ n > 0:
            n = -n                                                   # outward
        mid = (a + b) / 2 + n * 0.05
        box(names[k], (mid[0], mid[1], (room.FLOOR_Z + room.CEILING_Z) / 2),
            (np.linalg.norm(b - a) + 0.2, 0.1, room.CEILING_Z - room.FLOOR_Z), wall_materials[k], yaw=math.atan2(d[1], d[0]), collider=True)
    prism("ceiling", slab, room.CEILING_Z, room.CEILING_Z + 0.05, ceiling)

    # things on the dark grey wall, placed by (t along the wall, z)
    c = np.array(room.WALL_CORNER)
    g = room.unit(room.GREY_WALL_DEG)
    inward = np.array([-g[1], g[0]]) if (centre - c) @ np.array([-g[1], g[0]]) > 0 else np.array([g[1], -g[0]])
    yaw = math.atan2(g[1], g[0])

    def on_grey(name, t, z, depth, mat, proud=0.0):
        p = c + g * (t[0] + t[1]) / 2 + inward * (proud + depth / 2)
        return box(name, (p[0], p[1], (z[0] + z[1]) / 2), (t[1] - t[0], depth, z[1] - z[0]), mat, yaw=yaw)

    frame = material("door_frame", (0.06, 0.065, 0.07), roughness=0.5)
    leaf = material("door_leaf", (0.085, 0.092, 0.10), roughness=0.55)
    steel = material("door_steel", (0.6, 0.6, 0.6), roughness=0.3, metallic=1.0)
    (f0, f1), (l0, l1) = room.DOOR_FRAME_T, room.DOOR_LEAF_T
    on_grey("door_frame_left", (f0, l0), (room.FLOOR_Z, room.DOOR_TOP_Z + 0.06), 0.03, frame)
    on_grey("door_frame_right", (l1, f1), (room.FLOOR_Z, room.DOOR_TOP_Z + 0.06), 0.03, frame)
    on_grey("door_frame_top", (l0, l1), (room.DOOR_TOP_Z, room.DOOR_TOP_Z + 0.06), 0.03, frame)
    on_grey("door_leaf", (l0, l1), (room.FLOOR_Z + 0.005, room.DOOR_TOP_Z), 0.012, leaf)
    lever = room.LEVER
    on_grey("door_lever", lever["t"], (lever["z"] - 0.01, lever["z"] + 0.01), 0.02, steel, proud=0.05)
    on_grey("door_lever_rose", (lever["t"][0] - 0.01, lever["t"][0] + 0.04), (lever["z"] - 0.025, lever["z"] + 0.025), 0.05, steel, proud=0.012)
    k = room.KEYHOLE
    on_grey("door_keyhole", (k["t"] - 0.025, k["t"] + 0.025), (k["z"] - 0.025, k["z"] + 0.025), 0.012, steel, proud=0.012)
    glass = material("door_glazing", (0.75, 0.82, 0.85), roughness=0.2, emission=(0.8, 0.95, 1.0, 0.7))
    on_grey("door_vision_strip", room.VISION_STRIP["t"], room.VISION_STRIP["z"], 0.004, glass, proud=0.012)
    paper = material("paper_white", (0.85, 0.85, 0.85), roughness=0.7)
    red = material("sign_red", (0.6, 0.05, 0.04), roughness=0.6)
    plastic = material("reader_grey", (0.45, 0.47, 0.5), roughness=0.4)
    s = room.SIGN
    on_grey("sign", s["t"], (s["z"][0] + 0.012, s["z"][1]), 0.003, paper)
    on_grey("sign_foot", s["t"], (s["z"][0], s["z"][0] + 0.012), 0.003, red)
    r = room.CARD_READER
    on_grey("card_reader", r["t"], r["z"], 0.02, plastic)
    on_grey("skirting_grey", (0.0, f0), (room.FLOOR_Z, room.FLOOR_Z + 0.03), 0.012, frame)

    # socket on the white wall
    w = room.unit(room.WHITE_WALL_DEG)
    w_in = np.array([-w[1], w[0]]) if (centre - c) @ np.array([-w[1], w[0]]) > 0 else np.array([w[1], -w[0]])
    so = room.SOCKET
    p = c + w * so["s"] + w_in * 0.006
    box("socket", (p[0], p[1], so["z"]), (so["size"], 0.012, so["size"]), paper, yaw=math.atan2(w[1], w[0]))


def build_trolley():
    t = room.TROLLEY
    nl, nr = np.array(t["near_left"]), np.array(t["near_right"])
    a = (nr - nl) / np.linalg.norm(nr - nl)                     # along the deck, towards the handle end
    b = np.array([-a[1], a[0]])
    if b[0] < 0:
        b = -b                                                  # away from the table
    centre = (nl + nr) / 2 + b * (t["width"] / 2 - t["shift_to_table"])
    yaw = math.atan2(a[1], a[0])
    teal = material("trolley_teal", (0.015, 0.30, 0.40), roughness=0.4)
    dark = material("trolley_dark", (0.05, 0.055, 0.06), roughness=0.5)
    zt = t["deck_top_z"]
    box("trolley_deck", (centre[0], centre[1], zt - t["deck_thickness"] / 2), (t["length"], t["width"], t["deck_thickness"]), teal, yaw=yaw)
    wheel_r = (zt - t["deck_thickness"] - room.FLOOR_Z) / 2
    for k, (sa, sb) in enumerate(((-1, -1), (-1, 1), (1, -1), (1, 1))):
        p = centre + a * sa * (t["length"] / 2 - 0.09) + b * sb * (t["width"] / 2 - 0.07)
        cylinder(f"trolley_wheel_{k}", (p[0], p[1], room.FLOOR_Z + wheel_r), wheel_r, 0.03, dark, axis=(b[0], b[1], 0.0))
    end = centre + a * (t["length"] / 2 - 0.035)
    left, right = end - b * (t["width"] / 2 - 0.05), end + b * (t["width"] / 2 - 0.05)
    top = t["handle_top_z"]
    pts = [(*left, zt), (*left, top - 0.03), (*(left + b * 0.03), top), (*(right - b * 0.03), top), (*right, top - 0.03), (*right, zt)]
    tube("trolley_handle", pts, 0.013, dark)
    brace_z = zt + 0.45 * (top - zt)
    tube("trolley_handle_brace", [(*left, brace_z), (*right, brace_z)], 0.01, dark)
    white = material("cable_white", (0.8, 0.8, 0.8), roughness=0.5)
    tube("cable", room.CABLE, 0.003, white)
    px, py = room.PAPER_ON_FLOOR
    box("paper_on_floor", (px, py, room.FLOOR_Z + 0.001), (0.07, 0.05, 0.002), white, yaw=0.5)


def build_panel():
    a, b = (np.array(p) for p in room.PANEL_EDGE)
    v = (b - a) / np.linalg.norm(b - a)
    h = np.array([v[1], -v[0], 0.0])
    h /= np.linalg.norm(h)
    if h[1] > 0:
        h = -h                                                  # away from the table (towards -y)
    n = np.cross(v, h)
    length = np.linalg.norm(b - a)
    centre = (a + b) / 2 + h * room.PANEL_WIDTH / 2 - n * np.sign(n[2]) * room.PANEL_THICKNESS / 2
    grey = material("panel_grey", (0.13, 0.15, 0.18), roughness=0.5)
    box("leaning_panel", centre, (length, room.PANEL_WIDTH, room.PANEL_THICKNESS), grey, rotation=np.stack([v, h, n], 1))


def build_lights(only=None):
    """Area lights at the ceiling fittings and a uniform world.  `only` (index, or "world") leaves the others dark at
    unit strength: the basis images for measure/fit_lights.py."""
    for k, (x, y) in enumerate(room.LIGHTS):
        rgb = np.array(LIGHTING["lights"][k], float) if only is None else np.full(3, BASIS_POWER_W if only == k else 0.0)
        data = bpy.data.lights.new(f"ceiling_light_{k}", "AREA")
        data.shape = "RECTANGLE"
        data.size, data.size_y = room.LIGHT_SIZE
        data.energy = float(rgb.max())
        data.color = tuple(rgb / max(rgb.max(), 1e-9))
        obj = bpy.data.objects.new(f"ceiling_light_{k}", data)
        obj.location = (x, y, room.CEILING_Z - 0.01)
        bpy.context.scene.collection.objects.link(obj)
    world = bpy.data.worlds.new("world")
    world.use_nodes = True
    rgb = np.array(LIGHTING["world"], float) if only is None else np.full(3, BASIS_WORLD if only == "world" else 0.0)
    bg = world.node_tree.nodes["Background"]
    bg.inputs["Color"].default_value = (*(rgb / max(rgb.max(), 1e-9)), 1.0)
    bg.inputs["Strength"].default_value = float(rgb.max())
    bpy.context.scene.world = world


BASIS_POWER_W = 20.0
BASIS_WORLD = 0.5


def build_scene(only_light=None):
    scene = reset()
    build_table()
    build_room()
    build_trolley()
    build_panel()
    build_lights(only_light)
    return scene


# ---------------------------------------------------------------------------------------------- outputs
def export_usd(path: Path):
    """USD with UsdPreviewSurface materials and copied textures; static colliders are added with pxr afterwards."""
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.usd_export(filepath=str(path), export_materials=True, generate_preview_surface=True, export_textures_mode="NEW",
                          overwrite_textures=True, relative_paths=True, export_lights=True, export_cameras=False,
                          root_prim_path="/Environment", convert_world_material=False, export_uvmaps=True, export_normals=True,
                          evaluation_mode="RENDER", selected_objects_only=False)
    from pxr import Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade
    stage = Usd.Stage.Open(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = stage.GetPrimAtPath("/Environment")
    stage.SetDefaultPrim(root)
    friction = UsdShade.Material.Define(stage, "/Environment/physics_materials/table")
    api = UsdPhysics.MaterialAPI.Apply(friction.GetPrim())
    api.CreateStaticFrictionAttr(0.5)       # laminate against plastic / metal: assumed, not measured
    api.CreateDynamicFrictionAttr(0.4)
    api.CreateRestitutionAttr(0.0)
    done = []
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdGeom.Mesh) and (prim.GetParent().GetName() in COLLIDERS or prim.GetName() in COLLIDERS):
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.MeshCollisionAPI.Apply(prim).CreateApproximationAttr("convexHull")     # every collider is a convex box or prism
            if prim.GetParent().GetName() in ("table_top", "rail"):
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(friction, UsdShade.Tokens.weakerThanDescendants, "physics")
            done.append(prim.GetParent().GetName())
    missing = sorted(set(COLLIDERS) - set(done))
    if missing:
        raise RuntimeError(f"colliders not found in the exported USD: {missing}")
    # Blender's exported light intensities are far too low for Isaac Sim's RTX renderer: measure/isaac_render.py
    # --calibrate measured the factor that restores the recorded table brightness there.
    scale_file = HERE / "measure/isaac.json"
    scale = json.loads(scale_file.read_text())["light_scale"] if scale_file.exists() else 1.0
    for prim in Usd.PrimRange(root):
        if prim.IsA(UsdLux.RectLight):
            attr = UsdLux.RectLight(prim).GetIntensityAttr()
            attr.Set(attr.Get() * scale)
    world = np.array(LIGHTING["world"], float)
    if world.max() > 0:                     # the fitted ambient term (zero for this episode)
        dome = UsdLux.DomeLight.Define(stage, "/Environment/ambient")
        dome.CreateIntensityAttr(float(world.max()) * scale)
        dome.CreateColorAttr(tuple((world / world.max()).tolist()))
    stage.GetRootLayer().Save()
    print("USD", path, "colliders", sorted(done))


def setup_render(scene, samples=128):
    scene.render.engine = "CYCLES"
    prefs = bpy.context.preferences.addons["cycles"].preferences
    for kind in ("OPTIX", "CUDA"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
            if any(d.type == kind for d in prefs.devices):
                for d in prefs.devices:
                    d.use = d.type == kind
                scene.cycles.device = "GPU"
                break
        except Exception:
            continue
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False


def set_camera(scene, record):
    k = record["camera"]
    data = bpy.data.cameras.new("view")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36.0
    data.lens = k["fx"] * 36.0 / k["width"]
    data.shift_x = -(k["cx"] - (k["width"] - 1) / 2) / k["width"]
    data.shift_y = (k["cy"] - (k["height"] - 1) / 2) / k["width"]
    data.clip_start, data.clip_end = 0.01, 50.0
    obj = bpy.data.objects.new("view", data)
    T = np.array(k["T_station_cam"]) @ np.diag([1.0, -1.0, -1.0, 1.0])      # OpenCV optical frame -> Blender camera
    obj.matrix_world = Matrix(T.tolist())
    scene.collection.objects.link(obj)
    scene.camera = obj
    scene.render.resolution_x, scene.render.resolution_y = k["width"], k["height"]
    scene.render.resolution_percentage = 100
    return obj


def render_views(scene, only=None, basis=None):
    """Comparison renders.  With `basis` (a light index or "world") the head view is rendered in linear light
    (16-bit, no view transform) to work/basis_<basis>.png instead."""
    views = json.loads((WORK / "views.json").read_text())
    out = OUT / "renders"
    out.mkdir(parents=True, exist_ok=True)
    setup_render(scene)
    if basis is not None:
        scene.view_settings.view_transform = "Raw"
        scene.render.image_settings.color_depth = "16"
        scene.cycles.samples = 256
        only = ["head_000"]
    robot_dark = material("robot_dark", (0.02, 0.02, 0.022), roughness=0.5)
    robot_white = material("robot_white", (0.8, 0.8, 0.8), roughness=0.4)
    for key, record in views.items():
        if only and key not in only:
            continue
        cam = set_camera(scene, record)
        robot = []
        for colour, mat in (("dark", robot_dark), ("white", robot_white)):
            bpy.ops.wm.ply_import(filepath=str(WORK / f"robot_{key}_{colour}.ply"))
            obj = bpy.context.active_object
            obj.data.materials.append(mat)
            robot.append(obj)
        scene.render.filepath = str(out / f"blender_{key}.png") if basis is None else str(WORK / f"basis_{basis}.png")
        bpy.ops.render.render(write_still=True)
        if key == "head_000" and basis is None:            # table silhouette without the robot, for the outline check
            for obj in robot:
                obj.hide_render = True
            saved = {}
            flat = {True: material("mask_white", (0, 0, 0), emission=(1, 1, 1, 1.0)), False: material("mask_black", (0, 0, 0), specular=0.0)}
            for obj in scene.objects:
                if obj.type == "MESH" and not obj.hide_render:
                    saved[obj.name] = obj.data.materials[0]
                    obj.data.materials[0] = flat[obj.name == "table_top"]
            lights = [o for o in scene.objects if o.type == "LIGHT"]
            for o in lights:
                o.hide_render = True
            strength = scene.world.node_tree.nodes["Background"].inputs["Strength"]
            old, strength.default_value = strength.default_value, 0.0
            scene.cycles.samples, scene.cycles.use_denoising = 16, False
            scene.render.filepath = str(out / f"blender_{key}_table_mask.png")
            bpy.ops.render.render(write_still=True)
            scene.cycles.samples, scene.cycles.use_denoising = 128, True
            strength.default_value = old
            for o in lights:
                o.hide_render = False
            for name, mat in saved.items():
                scene.objects[name].data.materials[0] = mat
        for obj in robot + [cam]:
            bpy.data.objects.remove(obj, do_unlink=True)


if __name__ == "__main__":
    args = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    if "--basis" in args:           # one linear head-view render per light, for measure/fit_lights.py
        for which in [*range(len(room.LIGHTS)), "world"]:
            render_views(build_scene(which), basis=which)
        sys.exit(0)
    scene = build_scene()
    if "--usd" in args:
        export_usd(OUT / "environment.usda")
    if "--blend" in args:
        bpy.ops.wm.save_as_mainfile(filepath=str(OUT / "environment.blend"))
    if "--render" in args:
        only = [a for a in args if not a.startswith("--")]
        render_views(scene, only or None)
