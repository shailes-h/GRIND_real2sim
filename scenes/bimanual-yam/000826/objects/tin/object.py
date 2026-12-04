"""Eclipse mints tin: flat steel tin with an hourglass plan with a hinged lid (kept closed, rigid)."""
import math
import os

import bmesh
import bpy

L, W, H = 0.084, 0.039, 0.016      # length (X), end width (Y), height (Z); L:W = 2.15 measured in the top view, scale provisional
WAIST = 0.0027                    # each long side curves in by this much at mid-length (waist/end width = 0.865 in the top view)
R = 0.005                          # plan corner radius
LID_H, LID_OUT = 0.0055, 0.0005    # lid skirt height and how far it stands proud of the body
HERE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "workspace")


def rounded_rect(l, w, r, n=8, m=12):
    """Rounded rectangle whose long sides curve inward by WAIST at mid-length (hourglass plan of this tin)."""
    xc = l / 2 - r

    def arc(cx, cy, a0):
        return [(cx + r * math.cos(math.radians(a0 + 90 * i / n)), cy + r * math.sin(math.radians(a0 + 90 * i / n))) for i in range(n + 1)]

    def side(x_from, x_to, sign):
        out = []
        for i in range(1, m):
            x = x_from + (x_to - x_from) * i / m
            out.append((x, sign * (w / 2 - WAIST * (1 - (x / xc) ** 2))))
        return out

    return (arc(xc, w / 2 - r, 0) + side(xc, -xc, 1) + arc(-xc, w / 2 - r, 90)
            + arc(-xc, -w / 2 + r, 180) + side(-xc, xc, -1) + arc(xc, -w / 2 + r, 270))


def prism(name, l, w, r, z0, z1, edge=0.0012):
    bm = bmesh.new()
    vs = [bm.verts.new((x, y, z0)) for x, y in rounded_rect(l, w, r)]
    base = bm.faces.new(vs)
    top = bmesh.ops.extrude_face_region(bm, geom=[base])
    bmesh.ops.translate(bm, verts=[v for v in top["geom"] if isinstance(v, bmesh.types.BMVert)], vec=(0, 0, z1 - z0))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    rim = [e for e in bm.edges if abs(e.verts[0].co.z - e.verts[1].co.z) < 1e-9]
    bmesh.ops.bevel(bm, geom=rim, offset=edge, segments=3, affect="EDGES", profile=0.5)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def material(name, color, metallic, rough, image=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if image:
        t = m.node_tree.nodes.new("ShaderNodeTexImage")
        t.image = bpy.data.images.load(os.path.join(HERE, image))
        t.image.pack()
        t.extension = "EXTEND"
        m.node_tree.links.new(t.outputs["Color"], b.inputs["Base Color"])
    return m


def build_scene():
    s = bpy.context.scene
    s["real2sim_asset_kind"] = "rigid"
    s["real2sim_front_axis"] = "+Y"
    s["real2sim_up_axis"] = "+Z"
    s["real2sim_units"] = "m"
    s["real2sim_mass_kg"] = 0.055        # full 40 g tin; assumption
    s["real2sim_friction"] = 0.45        # painted steel on wood / rubber; assumption
    s["real2sim_enable_ccd"] = True      # 16 mm thin: without CCD a 2 m/s landing tunnels and tumbles

    blue = material("tin_blue_paint", (0.01, 0.07, 0.42), 0.75, 0.28)
    steel = material("tin_bare_steel_rim", (0.72, 0.74, 0.78), 1.0, 0.25)
    label = material("tin_top_print", (0.02, 0.1, 0.5), 0.55, 0.3, "label_top.png")
    sticker = material("tin_bottom_sticker", (0.9, 0.9, 0.88), 0.0, 0.6)

    body = prism("tin_body", L - 2 * LID_OUT, W - 2 * LID_OUT, R - LID_OUT, 0.0, H - LID_H)
    body.data.materials.append(blue)
    body.data.materials.append(sticker)
    bm = bmesh.new()
    bm.from_mesh(body.data)
    bottom = max((f for f in bm.faces if f.normal.z < -0.9), key=lambda f: f.calc_area())
    bmesh.ops.inset_region(bm, faces=[bottom], thickness=0.007)   # sticker sits inside a blue margin
    bm.to_mesh(body.data)
    bm.free()
    for p in body.data.polygons:     # white best-before sticker on the underside
        if p.normal.z < -0.9 and p.area < 0.6 * L * W:
            p.material_index = 1

    lid = prism("tin_lid", L, W, R, H - LID_H, H)
    lid.data.materials.append(blue)
    lid.data.materials.append(label)
    lid.data.materials.append(steel)
    uv = lid.data.uv_layers.new(name="UVMap")
    for p in lid.data.polygons:
        if p.normal.z > 0.9:
            p.material_index = 1
        elif p.normal.z > 0.2 or (p.normal.z < -0.2):
            p.material_index = 2     # rolled rim of the lid shows bare metal
        for li in p.loop_indices:
            co = lid.data.vertices[lid.data.loops[li].vertex_index].co
            uv.data[li].uv = (co.x / L + 0.5, co.y / W + 0.5)
    lid.parent = body
