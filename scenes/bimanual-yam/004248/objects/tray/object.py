"""Black plastic fast-food serving tray (episode bimanual-yam/004248).

One swept rim/floor shell (truly concave, open dish), a visual-only field of raised oval anti-slip bumps, and
explicit compound convex collision pieces (floor slab + wall and lip pieces around the perimeter).
Long axis = X, short axis = Y, Z up, resting on z = 0, centred on the origin.  Metres.
Textures (dust albedo, roughness, grain normal) are generated here from the same constants, so changing a
dimension keeps geometry and maps in register.
"""
import math
import os

import bmesh
import bpy
import numpy as np

# ---------------------------------------------------------------- dimensions (m)
# Metric size: grind.scene.layout fitted the attempt-004 model (W = 0.350 assumed) to the tray's outline in the calibrated head
# camera (frame 0, table plane from fingertip contact): 0.873 +- 0.011, i.e. W = 305.5 mm, L = 403 mm: a 12 x 16 inch
# (305 x 406 mm) tray.  The rim section, measured as proportions of the rim width, and the bump lattice follow FIT too:
# the lattice was rectified on a floor plane at z = 0.018 m, 17 mm below the real floor (table at z = 0.033 m), which
# enlarged it by the same 13 +- 1 %.  Assumed thicknesses (T_WALL, FLOOR_T, BUMP_H) stay.
FIT = 0.873
W = 0.350 * FIT      # short side
L = 1.32 * W         # long side.  L/W = 1.32 measured in the top view (rectangle rectified with f = 600 px)
R = 0.160 * W        # outer plan corner radius: 56 mm at W = 350 (rectified top-view outline, all four corners 56-57)
H = 0.022 * FIT            # total height.  ASSUMED (typical for this tray type); no clean side view
RIM_W = 0.068 * W    # plan width outer edge -> floor (24 mm): rectified top view, 21-27 mm on the four sides
LIP_W = 0.010 * FIT        # plan width of the flat lip on top of the rim (wrist views: about 40 % of the rim width)
SKIRT = 0.006 * FIT        # how far the rolled outer edge turns down below the lip top.  ASSUMED from left wrist frame 460
T_WALL = 0.0025      # plastic thickness of rim and lip.  ASSUMED
FLOOR_T = 0.0025     # floor thickness.  ASSUMED
ROLL_R = 0.004 * FIT       # radius of the rolled outer edge
LIP_DROP = 0.0015 * FIT    # the lip slopes down towards the outside by this much (left wrist frame 460: lip is not level)
CREST_R = 0.004 * FIT      # radius where the lip turns into the inner wall
FILLET_R = 0.008 * FIT     # concave radius between inner wall and floor (wrist views show a soft concave transition)

# anti-slip bumps: staggered lattice measured in right wrist frames 600-780 rectified to the floor plane with the
# arm's forward kinematics (neighbour vectors (14.5,-6.5) and (12.5,10.5) mm -> rows along the long axis).
BUMP_PX = 0.0273 * FIT     # pitch along a row (long axis)
BUMP_PY = 0.00865 * FIT    # distance between neighbouring rows; alternate rows are shifted by BUMP_PX / 2
BUMP_L = 0.0095 * FIT      # bump length (along X)
BUMP_W = 0.0050 * FIT      # bump width
BUMP_H = 0.0008      # bump height.  ASSUMED (relief reads as shading only)
BUMP_MARGIN = 0.012 * FIT  # plain band between the wall foot and the first bumps

CORNER_SEG = 20      # visual segments per corner arc
COLL_CORNER_SEG = 6  # collision pieces per corner arc
TEX_PX_PER_M = 4400  # texture resolution (0.23 mm per pixel)

MASS_KG = 0.40 * FIT ** 2       # ASSUMED: polypropylene shell, ~0.17 m2 x 2.5 mm x 905 kg/m3 (at W = 0.350; area scales with FIT^2)
FRICTION = 0.30      # ASSUMED: smooth plastic on laminate
D_END = RIM_W + 0.006 * FIT   # where the swept section hands over to the flat floor caps


# ---------------------------------------------------------------- 2D helpers
def fillet_polyline(pts, radii, n=6):
    """Round the interior vertices of an open polyline [(d, z)] with the given radii (0 = keep sharp)."""
    out = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = (np.array(p, float) for p in (pts[i - 1], pts[i], pts[i + 1]))
        r = radii[i - 1]
        u, v = p0 - p1, p2 - p1
        lu, lv = np.linalg.norm(u), np.linalg.norm(v)
        u, v = u / lu, v / lv
        ang = math.acos(max(-1.0, min(1.0, float(u @ v))))
        if r <= 0 or ang > math.pi - 1e-3:
            out.append(tuple(p1))
            continue
        t = min(r / math.tan(ang / 2), 0.49 * lu, 0.49 * lv)
        r = t * math.tan(ang / 2)
        bis = (u + v) / np.linalg.norm(u + v)
        c = p1 + bis * (r / math.sin(ang / 2))
        a0, a1 = p1 + u * t, p1 + v * t
        s0 = math.atan2(*(a0 - c)[::-1])
        s1 = math.atan2(*(a1 - c)[::-1])
        ds = (s1 - s0 + math.pi) % (2 * math.pi) - math.pi
        for k in range(n + 1):
            s = s0 + ds * k / n
            out.append((c[0] + r * math.cos(s), c[1] + r * math.sin(s)))
    out.append(pts[-1])
    return out


def offset_polyline(pts, dist):
    """Parallel copy of an open polyline, moved `dist` to the right of the direction of travel (miter joints)."""
    P = [np.array(p, float) for p in pts]
    nrm = []
    for a, b in zip(P[:-1], P[1:]):
        d = (b - a) / np.linalg.norm(b - a)
        nrm.append(np.array([d[1], -d[0]]))
    out = [P[0] + nrm[0] * dist]
    for i in range(1, len(P) - 1):
        m = nrm[i - 1] + nrm[i]
        m /= np.linalg.norm(m)
        out.append(P[i] + m * dist / float(m @ nrm[i]))
    out.append(P[-1] + nrm[-1] * dist)
    return [tuple(p) for p in out]


def section():
    """Material cross-section of rim + floor edge as (top polyline, underside polyline), each [(d, z)] from the
    outer edge inwards; d = plan distance inwards from the outer outline."""
    top_ctrl = [(0.0, H - SKIRT), (0.0, H - LIP_DROP), (LIP_W, H), (RIM_W, FLOOR_T), (D_END, FLOOR_T)]
    top = fillet_polyline(top_ctrl, [ROLL_R, CREST_R, FILLET_R])
    under_ctrl = offset_polyline(top_ctrl, T_WALL)
    under_ctrl[0] = (under_ctrl[0][0], H - SKIRT)
    under_ctrl[-1] = (D_END, 0.0)
    under_ctrl[-2] = (under_ctrl[-2][0], 0.0)
    # the wall's underside must reach z = 0 where it meets the floor underside
    wall_dir = np.array(top_ctrl[3]) - np.array(top_ctrl[2])
    a = np.array(under_ctrl[2])
    under_ctrl[-2] = (a[0] + wall_dir[0] * (0.0 - a[1]) / wall_dir[1], 0.0)
    under = fillet_polyline(under_ctrl, [max(ROLL_R - T_WALL, 0.0005), max(CREST_R - T_WALL, 0.001), 0.003])
    return top, under


def plan_frame(nseg):
    """Perimeter samples of the rounded rectangle: list of (corner centre xy, unit outward direction)."""
    out = []
    for cx, cy, a0 in ((L / 2 - R, W / 2 - R, 0), (-L / 2 + R, W / 2 - R, 90), (-L / 2 + R, -W / 2 + R, 180), (L / 2 - R, -W / 2 + R, 270)):
        for i in range(nseg + 1):
            a = math.radians(a0 + 90 * i / nseg)
            out.append(((cx, cy), (math.cos(a), math.sin(a))))
    return out


def plan_point(frame, d):
    (cx, cy), (ux, uy) = frame
    return cx + (R - d) * ux, cy + (R - d) * uy


def rrect_sdf(x, y, hx, hy, r):
    """Signed distance to a rounded rectangle (negative inside); numpy arrays or scalars."""
    qx = np.abs(x) - (hx - r)
    qy = np.abs(y) - (hy - r)
    return np.hypot(np.maximum(qx, 0), np.maximum(qy, 0)) + np.minimum(np.maximum(qx, qy), 0) - r


def bump_centres():
    inset = RIM_W + BUMP_MARGIN + BUMP_W / 2
    hx, hy, r = L / 2 - inset, W / 2 - inset, max(R - inset, 0.002)
    pts = []
    nj = int(hy / BUMP_PY) + 1
    ni = int(hx / BUMP_PX) + 2
    for j in range(-nj, nj + 1):
        for i in range(-ni, ni + 1):
            x = (i + (0.5 if j % 2 else 0.0)) * BUMP_PX
            y = j * BUMP_PY
            if abs(x) + BUMP_L / 2 - BUMP_W / 2 < hx + 1e-9 and rrect_sdf(abs(x) + BUMP_L / 2 - BUMP_W / 2, y, hx, hy, r) < 0:
                pts.append((x, y))
    return pts


# ---------------------------------------------------------------- meshes
def new_object(name, bm, smooth=True):
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def planar_uv(ob):
    uv = ob.data.uv_layers.new(name="UVMap")
    for loop in ob.data.loops:
        co = ob.data.vertices[loop.vertex_index].co
        uv.data[loop.index].uv = (co.x / L + 0.5, co.y / W + 0.5)


def build_shell():
    top, under = section()
    loop2d = top + under[::-1]                     # closed around the material, open at the floor end
    n_top = len(top)
    frames = plan_frame(CORNER_SEG)
    bm = bmesh.new()
    rings = [[bm.verts.new((*plan_point(f, d), z)) for d, z in loop2d] for f in frames]
    nf, npts = len(frames), len(loop2d)
    for k in range(nf):
        a, b = rings[k], rings[(k + 1) % nf]
        for j in range(npts):
            j2 = (j + 1) % npts
            if j == n_top - 1:                     # floor-end edge: closed by the caps instead
                continue
            bm.faces.new((a[j], a[j2], b[j2], b[j]))
    # flat floor caps with their own vertices so the rim's smooth normals do not bleed into them
    floor_top = bm.faces.new([bm.verts.new((*plan_point(f, D_END), FLOOR_T)) for f in frames])
    floor_bot = bm.faces.new([bm.verts.new((*plan_point(f, D_END), 0.0)) for f in frames][::-1])
    bmesh.ops.recalc_face_normals(bm, faces=[f for f in bm.faces if f not in (floor_top, floor_bot)])
    if floor_top.normal.z < 0:
        floor_top.normal_flip()
    if floor_bot.normal.z > 0:
        floor_bot.normal_flip()
    ob = new_object("tray_body", bm)
    planar_uv(ob)
    return ob


def build_bumps():
    bm = bmesh.new()
    a, r, ns = (BUMP_L - BUMP_W) / 2, BUMP_W / 2, 6
    levels = [(0.0, -0.00005), (0.10, 0.55 * BUMP_H), (0.22, 0.92 * BUMP_H), (0.34, BUMP_H)]   # flat-topped plateau, rounded shoulder   # (inset fraction of r, height)
    for cx, cy in bump_centres():
        rings = []
        for inset, h in levels:
            rr = r * (1 - inset)
            ring = []
            for side, a0 in ((1, -90), (-1, 90)):
                for i in range(ns + 1):
                    t = math.radians(a0 + 180 * i / ns)
                    ring.append(bm.verts.new((cx + side * a + rr * math.cos(t), cy + rr * math.sin(t), FLOOR_T + h)))
            rings.append(ring)
        for lo, hi in zip(rings[:-1], rings[1:]):
            for i in range(len(lo)):
                i2 = (i + 1) % len(lo)
                bm.faces.new((lo[i], lo[i2], hi[i2], hi[i]))
        bm.faces.new(rings[-1])
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    ob = new_object("tray_floor_bumps", bm)
    planar_uv(ob)
    return ob


def hull_object(name, points, parent):
    bm = bmesh.new()
    for p in points:
        bm.verts.new(p)
    bmesh.ops.convex_hull(bm, input=bm.verts)
    ob = new_object(name, bm, smooth=False)
    ob.parent = parent
    ob.hide_render = True
    ob.display_type = "WIRE"
    ob["real2sim_collision_proxy"] = True
    ob["real2sim_collision_approximation"] = "convexHull"
    return ob


def build_colliders(parent):
    """Compound convex collider: floor slab + (wall piece, lip piece) per perimeter segment.  The wall piece is the
    straight chord of the inner wall (the 8 mm fillet at its foot is not represented: < 1.5 mm difference); the lip
    piece is the hull of lip + rolled edge, so the small hollow under the lip is filled.  Bumps are not collided."""
    frames = plan_frame(COLL_CORNER_SEG)
    wall_sec = [(LIP_W, H), (RIM_W, FLOOR_T), (RIM_W, 0.0), (RIM_W - T_WALL * 1.3, 0.0), (LIP_W - T_WALL, H - T_WALL), (LIP_W - T_WALL, H)]
    lip_sec = [(0.0, H - SKIRT), (0.0, H - LIP_DROP - ROLL_R * 0.4), (ROLL_R * 0.4, H - LIP_DROP), (LIP_W, H), (LIP_W, H - T_WALL), (T_WALL, H - SKIRT)]
    floor_pts = [(*plan_point(f, RIM_W - T_WALL), z) for f in frames for z in (0.0, FLOOR_T)]
    hull_object("collision_floor", floor_pts, parent)
    nf = len(frames)
    for k in range(nf):
        f0, f1 = frames[k], frames[(k + 1) % nf]
        if f0 == f1:
            continue
        for name, sec in (("wall", wall_sec), ("lip", lip_sec)):
            pts = [(*plan_point(f, d), z) for f in (f0, f1) for d, z in sec]
            hull_object(f"collision_{name}_{k:02d}", pts, parent)


# ---------------------------------------------------------------- textures
def smooth_noise(rng, shape, lo, hi):
    """Band-limited tileable noise: wavelengths between lo and hi pixels, unit variance."""
    f = np.fft.rfft2(rng.standard_normal(shape))
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    fr = np.hypot(fx, fy)
    band = np.exp(-(fr * lo) ** 2 * 0.5) if hi is None else ((fr > 1.0 / hi) & (fr < 1.0 / lo)).astype(float)
    n = np.fft.irfft2(f * band, s=shape)
    return n / (n.std() + 1e-12)


def make_image(name, arr, colorspace):
    h, w = arr.shape[:2]
    if arr.ndim == 2:
        arr = np.repeat(arr[:, :, None], 3, axis=2)
    rgba = np.concatenate([arr, np.ones((h, w, 1))], axis=2).astype(np.float32)
    img = bpy.data.images.new(name, w, h, alpha=False)
    img.pixels.foreach_set(np.clip(rgba, 0, 1).ravel())
    img.filepath_raw = os.path.join(bpy.app.tempdir, name + ".png")
    img.file_format = "PNG"
    img.save()
    img.pack()
    img.colorspace_settings.name = colorspace
    return img


def build_textures():
    w, h = int(round(L * TEX_PX_PER_M)), int(round(W * TEX_PX_PER_M))
    x = ((np.arange(w) + 0.5) / w - 0.5) * L
    y = ((np.arange(h) + 0.5) / h - 0.5) * W
    X, Y = np.meshgrid(x, y)
    rng = np.random.default_rng(4248)
    px = L / w

    d_out = -rrect_sdf(X, Y, L / 2, W / 2, R)                       # distance inwards from the outer edge
    floor = np.clip((d_out - (RIM_W + 0.002)) / 0.002, 0, 1)        # grained floor (wall foot fillet stays smooth)
    # bump mask from the same lattice as the geometry
    j = np.round(Y / BUMP_PY)
    shift = np.where(np.mod(j, 2) == 1, 0.5, 0.0)
    i = np.round(X / BUMP_PX - shift)
    bx, by = X - (i + shift) * BUMP_PX, Y - j * BUMP_PY
    sd = np.hypot(np.maximum(np.abs(bx) - (BUMP_L - BUMP_W) / 2, 0), by) - BUMP_W / 2
    inset = RIM_W + BUMP_MARGIN + BUMP_W / 2
    cx, cy = (i + shift) * BUMP_PX, j * BUMP_PY
    valid = rrect_sdf(np.abs(cx) + BUMP_L / 2 - BUMP_W / 2, cy, L / 2 - inset, W / 2 - inset, max(R - inset, 0.002)) < 0
    valid &= np.abs(cx) + BUMP_L / 2 - BUMP_W / 2 < L / 2 - inset + 1e-9
    bump = np.clip(-sd / 0.0004, 0, 1) * valid

    # moulded grain of the floor: fine pebbled relief (about 1 mm cells), absent on bump tops and on the rim
    grain = smooth_noise(rng, (h, w), 0.0006 / px, 0.0016 / px)
    height = grain * 0.000035 * floor * (1 - bump)                  # metres
    gy, gx = np.gradient(height, px)
    nrm = np.stack([-gx, -gy, np.ones_like(gx)], axis=2)
    nrm /= np.linalg.norm(nrm, axis=2, keepdims=True)
    normal = nrm * 0.5 + 0.5

    # dust / wear: large soft blotches plus fine speckle, strongest on the floor, light on the rim
    blotch = np.clip(0.5 + 0.28 * smooth_noise(rng, (h, w), 0.05 / px, None) + 0.12 * smooth_noise(rng, (h, w), 0.008 / px, None), 0, 1)
    speck = np.clip(smooth_noise(rng, (h, w), 0.0005 / px, 0.002 / px) - 1.6, 0, 1.5)
    dust = (0.25 + 0.75 * blotch) * (0.35 + 0.65 * floor)
    base = np.array([0.0050, 0.0054, 0.0060])                           # black polypropylene (top camera: tray ~1.5 % of table luminance)
    dust_col = np.array([0.030, 0.031, 0.032])
    lin = base + (dust_col - base) * (0.30 * dust + 0.25 * speck * floor)[..., None]
    lin = lin + 0.012 * (bump * (1 - 0.3 * blotch))[..., None]       # bump tops are scuffed: they read lighter than the floor in every wrist view
    srgb = np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(np.maximum(lin, 1e-9), 1 / 2.4) - 0.055)

    rough = 0.24 + 0.10 * blotch                                     # glossy rim with a little haze
    rough = rough * (1 - floor) + (0.46 + 0.16 * blotch + 0.03 * grain) * floor
    rough = rough * (1 - bump) + (0.60 + 0.08 * blotch) * bump       # scuffed bump tops scatter more than the floor
    return (make_image("tray_albedo", srgb, "sRGB"), make_image("tray_roughness", rough, "Non-Color"),
            make_image("tray_normal", normal, "Non-Color"))


def build_material():
    albedo, rough, normal = build_textures()
    m = bpy.data.materials.new("tray_black_plastic")
    m.use_nodes = True
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (0.012, 0.013, 0.014, 1)
    b.inputs["Roughness"].default_value = 0.4
    b.inputs["Metallic"].default_value = 0.0
    b.inputs["IOR"].default_value = 1.49
    ta = nt.nodes.new("ShaderNodeTexImage"); ta.image = albedo
    tr = nt.nodes.new("ShaderNodeTexImage"); tr.image = rough
    tn = nt.nodes.new("ShaderNodeTexImage"); tn.image = normal
    nm = nt.nodes.new("ShaderNodeNormalMap")
    nm.inputs["Strength"].default_value = 1.0
    nt.links.new(ta.outputs["Color"], b.inputs["Base Color"])
    nt.links.new(tr.outputs["Color"], b.inputs["Roughness"])
    nt.links.new(tn.outputs["Color"], nm.inputs["Color"])
    nt.links.new(nm.outputs["Normal"], b.inputs["Normal"])
    return m


def build_scene():
    s = bpy.context.scene
    s["real2sim_asset_kind"] = "rigid"
    s["real2sim_front_axis"] = "+Y"
    s["real2sim_up_axis"] = "+Z"
    s["real2sim_units"] = "m"
    s["real2sim_mass_kg"] = MASS_KG
    s["real2sim_friction"] = FRICTION
    s["real2sim_enable_ccd"] = True        # 22 mm tall, 2.5 mm walls

    mat = build_material()
    body = build_shell()
    body.data.materials.append(mat)
    body["real2sim_collision"] = False     # replaced by the compound convex pieces below
    bumps = build_bumps()
    bumps.data.materials.append(mat)
    bumps.parent = body
    bumps["real2sim_collision"] = False    # 0.8 mm relief: visual only
    bumps["real2sim_detail"] = True
    build_colliders(body)
