"""Small camping pot / pan: green-enamelled aluminium shell, black non-stick inside, rolled steel-coloured rim with a
stepped lip, and a hairpin wire handle riveted under the rim (rigid, extended pose).

Frame: metres, Z up, pot axis on the origin, underside on z=0, handle pointing along +Y (front).
All sizes are named constants; the absolute scale is provisional (top-camera mm/px), proportions are measured.
"""
import math

import bmesh
import bpy

# Metric size: grind.scene.layout fitted the attempt-006 model to the pot's outline in the calibrated head camera (frame 0,
# table plane from fingertip contact): 0.952 +- 0.015 of the provisional size.  Every measured length is multiplied by FIT;
# the assumed sheet thicknesses are not.
FIT = 0.952

# ---- shell (lathe profile) -------------------------------------------------------------------------------------
# Scale anchor: RIM_OD. Everything else was fitted as a ratio to it (joint rim-circle + body-outline fit in the left wrist
# frames 451 and 541, pinhole fx=385 px; see the final report), so rescale all lengths together if RIM_OD changes.
RIM_OD = 0.150 * FIT        # outer diameter of the rolled rim. head cam: rim major axis 95 px; tin on the table 48.4 px / 84 mm
H = 0.065 * FIT             # overall height. fit: 0.065-0.069 (rms 1 px in f451); head-cam floor parallax gives ~0.055-0.065
BODY_OD = 0.125 * FIT       # outer diameter of the straight body wall. fit: 0.122-0.128
CREASE_DR = 0.0077 * FIT    # the flared lip: crease ring seen inside the rim is this far in from the rim edge (f451: 11 px)...
CREASE_DZ = 0.0055 * FIT    # ...and this far below the rim top (far-side band width in f451; +-2 mm)
BLEND_ANGLE = 45.0    # the wall curves out to the crease over this arc angle (ASSUMED smooth; no line is visible below the crease)
BEAD_R = 0.0013 * FIT       # radius of the rolled rim bead (bright ring ~2.5-3 mm wide in left f451)
CORNER_R = 0.007 * FIT      # outside radius of the floor-to-wall corner (head cam: flat floor radius ~55.5 mm inside)
WALL_T = 0.0010       # sheet thickness: ASSUMED (not resolvable in any view)
FLOOR_T = 0.0015      # floor thickness: ASSUMED
PAINT_TOP_DZ = 0.0085 * FIT  # green enamel stops this far below the rim top; bare metal above (thin bright band under the rim)

# ---- handle (hairpin wire, rises away from the pot) --------------------------------------------------------------
# Side profile (distance from the pot axis, height relative to the rim top), from ray/plane intersection in f451 and
# f541 with the tip distance taken from the top camera (f761: tip 66 px beyond the rim edge of a 95 px rim).
HANDLE_PROFILE = [(r and r * FIT, dz * FIT) for r, dz in [(None, -0.0225), (0.080, 0.003), (0.104, 0.022), (0.175, 0.049)]]   # first radius = body wall
HANDLE_W_ROOT = 0.019 * FIT  # centre distance of the two wires at the pot (head f761 ~9 px; left f016 ~22 mm)
HANDLE_W_TIP = 0.025 * FIT   # centre distance at the far end (head f761 ~13.5 px)
WIRE_D = 0.003 * FIT        # wire diameter (left f451: ~4-5 px at 1.5 px/mm)
BRACKET_W = 0.056 * FIT     # bracket plate width along the wall
BRACKET_H = 0.010 * FIT
BRACKET_T = 0.0012
RIVET_SPACING = 0.045 * FIT  # left f016: outside rivet heads ~90 px apart at ~2 px/mm
RIVET_R = 0.003 * FIT

# ---- physics assumptions ---------------------------------------------------------------------------------------
MASS_KG = 0.14 * FIT ** 2        # 1 mm aluminium shell (0.0415 m^2 -> 0.112 kg) + steel wire, bracket, rivets ~0.025 kg; ASSUMED (at the provisional size; area scales with FIT^2)
FRICTION = 0.30       # painted aluminium base on laminate table; ASSUMED

N_SEG = 96            # visual lathe segments
N_COL = 24            # collision sectors

RO = RIM_OD / 2                   # rim outer radius
RB = BODY_OD / 2                  # body wall outer radius
R_CREASE = RO - CREASE_DR
_th = math.radians(BLEND_ANGLE)
BLEND_R = (R_CREASE - RB) / (1 - math.cos(_th))      # radius of the wall-to-lip blend arc
Z_CREASE = H - CREASE_DZ
Z_WALL_TOP = Z_CREASE - BLEND_R * math.sin(_th)       # where the straight wall ends


def arc(cx, cz, r, a0, a1, n):
    return [(cx + r * math.cos(math.radians(a0 + (a1 - a0) * i / n)), cz + r * math.sin(math.radians(a0 + (a1 - a0) * i / n)))
            for i in range(n + 1)]


def outer_stations(n_corner, n_blend):
    """Outside (r, z) of the shell from the floor edge up to the underside of the bead."""
    p = arc(RB - CORNER_R, CORNER_R, CORNER_R, -90, 0, n_corner)
    p += arc(RB + BLEND_R, Z_WALL_TOP, BLEND_R, 180, 180 - BLEND_ANGLE, n_blend)
    p += [(RO - BEAD_R, H - BEAD_R)]
    return p


def inner_stations(n_corner, n_blend):
    """Inside surface matching outer_stations point for point (offset by the sheet thickness)."""
    rc = CORNER_R - WALL_T
    p = arc(RB - CORNER_R, CORNER_R + (FLOOR_T - WALL_T), rc, -90, 0, n_corner)
    p += arc(RB + BLEND_R, Z_WALL_TOP, BLEND_R + WALL_T, 180, 180 - BLEND_ANGLE, n_blend)
    p += [(RO - BEAD_R - 1.2 * WALL_T, H - BEAD_R)]
    return p


def shell_profile():
    """(r, z, material) polyline from the underside centre, up the outside, over the rim and down the inside."""
    p = [(0.0, 0.0, "out")]
    p += [(r, z, "out" if z < H - PAINT_TOP_DZ else "rim") for r, z in outer_stations(10, 8)]
    # rolled bead at the edge of the lip
    p += [(r, z, "rim") for r, z in arc(RO - BEAD_R, H - BEAD_R, BEAD_R, -60, 180, 12)]
    p += [(r, z, "in") for r, z in reversed(inner_stations(10, 8))]
    p += [(0.0, FLOOR_T, "in")]
    return p


def lathe(name, profile, mats):
    bm = bmesh.new()
    rings = []
    for r, z, _ in profile:
        if r < 1e-9:
            rings.append([bm.verts.new((0, 0, z))])
        else:
            rings.append([bm.verts.new((r * math.cos(2 * math.pi * k / N_SEG), r * math.sin(2 * math.pi * k / N_SEG), z))
                          for k in range(N_SEG)])
    for i in range(len(profile) - 1):
        a, b = rings[i], rings[i + 1]
        mi = mats.index(profile[i + 1][2] if profile[i][2] != "rim" or profile[i + 1][2] == "rim" else "rim")
        for k in range(N_SEG):
            k2 = (k + 1) % N_SEG
            if len(a) == 1:
                f = bm.faces.new((a[0], b[k], b[k2]))
            elif len(b) == 1:
                f = bm.faces.new((a[k], b[0], a[k2]))
            else:
                f = bm.faces.new((a[k], b[k], b[k2], a[k2]))
            f.material_index = mi
            f.smooth = True
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def mesh_object(name, bm, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = smooth
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    return ob


def _unit(v):
    l = math.sqrt(sum(c * c for c in v))
    return tuple(c / l for c in v)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


BRACKET_Z1 = Z_WALL_TOP - 0.0005          # bracket sits on the straight wall right under the flared lip
BRACKET_Z0 = BRACKET_Z1 - BRACKET_H
HANDLE_ROOT_R = RB + BRACKET_T + WIRE_D / 2 + 0.0005


def handle_side_profile(smooth):
    """(radius, z) of the wire centre line from the bracket to the tip extreme."""
    pts = [(HANDLE_ROOT_R if r is None else r, H + dz) for r, dz in HANDLE_PROFILE]
    for _ in range(smooth):                 # corner cutting keeps the end points
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            out.append((0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]))
            out.append((0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1]))
        out.append(pts[-1])
        pts = out
    return pts


def handle_path(smooth=2, tip_steps=12):
    """3D centre line of the hairpin: left wire from the bracket, round end in the plane of the last run, right wire."""
    prof = handle_side_profile(smooth)
    (r1, z1), (r2, z2) = handle_side_profile(0)[-2:]
    d = _unit((0.0, r2 - r1, z2 - z1))     # direction of the last straight run
    rt = HANDLE_W_TIP / 2
    r_end, z_end = r2 - WIRE_D / 2 * d[1], z2 - WIRE_D / 2 * d[2]      # tip extreme is the wire's outer surface
    c = (0.0, r_end - rt * d[1], z_end - rt * d[2])                    # centre of the round end
    r_splay0 = handle_side_profile(0)[1][0]

    def half_w(r):
        f = min(max((r - r_splay0) / (c[1] - r_splay0), 0.0), 1.0)
        return (HANDLE_W_ROOT + (HANDLE_W_TIP - HANDLE_W_ROOT) * f) / 2

    side = [(r, z) for r, z in prof if r < c[1] - 1e-6]
    left = [(-half_w(r), r, z) for r, z in side]
    tip = [(-rt * math.cos(math.radians(a)), c[1] + rt * math.sin(math.radians(a)) * d[1], c[2] + rt * math.sin(math.radians(a)) * d[2])
           for a in [180.0 * i / tip_steps for i in range(tip_steps + 1)]]
    right = [(half_w(r), r, z) for r, z in reversed(side)]
    return left + tip + right


def path_frames(pts):
    """Per-point (n1, n2) cross-section axes; n2 stays close to 'up' so square sections do not twist."""
    frames = []
    for i in range(len(pts)):
        a, b = pts[max(i - 1, 0)], pts[min(i + 1, len(pts) - 1)]
        t = _unit(tuple(b[k] - a[k] for k in range(3)))
        up = (0.0, 0.0, 1.0) if abs(t[2]) < 0.9 else (0.0, 1.0, 0.0)
        n1 = _unit(_cross(t, up))
        n2 = _cross(n1, t)
        frames.append((n1, n2))
    return frames


def tube(name, pts, radius, n=12):
    bm = bmesh.new()
    rings = []
    for p, (n1, n2) in zip(pts, path_frames(pts)):
        rings.append([bm.verts.new(tuple(p[k] + radius * (math.cos(2 * math.pi * j / n) * n1[k] + math.sin(2 * math.pi * j / n) * n2[k])
                                         for k in range(3))) for j in range(n)])
    for a, b in zip(rings[:-1], rings[1:]):
        for k in range(n):
            bm.faces.new((a[k], a[(k + 1) % n], b[(k + 1) % n], b[k]))
    bm.faces.new(rings[0])
    bm.faces.new(rings[-1])
    return mesh_object(name, bm)


def bracket_mesh(name):
    """Steel plate bent to the wall under the lip, with a rolled sleeve holding the wire ends."""
    bm = bmesh.new()
    half = BRACKET_W / 2 / RB             # half angle
    n = 12
    quads = []
    for i in range(n + 1):
        a = math.pi / 2 - half + 2 * half * i / n
        quads.append([bm.verts.new(((RB + d) * math.cos(a), (RB + d) * math.sin(a), z)) for d, z in
                      ((-0.0002, BRACKET_Z0), (BRACKET_T, BRACKET_Z0), (BRACKET_T, BRACKET_Z1), (-0.0002, BRACKET_Z1))])
    for a, b in zip(quads[:-1], quads[1:]):
        for k in range(4):
            bm.faces.new((a[k], a[(k + 1) % 4], b[(k + 1) % 4], b[k]))
    bm.faces.new(quads[0])
    bm.faces.new(quads[-1])
    # sleeve: a short horizontal tube across the plate that the wire ends plug into
    sr = WIRE_D / 2 + 0.0008
    sw = HANDLE_W_ROOT / 2 + 0.003
    zs = H + HANDLE_PROFILE[0][1]
    ringa, ringb = [], []
    for k in range(12):
        a = 2 * math.pi * k / 12
        ringa.append(bm.verts.new((-sw, HANDLE_ROOT_R + sr * math.cos(a), zs + sr * math.sin(a))))
        ringb.append(bm.verts.new((sw, HANDLE_ROOT_R + sr * math.cos(a), zs + sr * math.sin(a))))
    for k in range(12):
        bm.faces.new((ringa[k], ringa[(k + 1) % 12], ringb[(k + 1) % 12], ringb[k]))
    bm.faces.new(ringa)
    bm.faces.new(ringb)
    return mesh_object(name, bm)


def rivets_mesh(name):
    """Dome rivet heads: two outside on the bracket, two inside on the non-stick wall."""
    bm = bmesh.new()
    zc = (BRACKET_Z0 + BRACKET_Z1) / 2
    for sx in (-1, 1):
        ang = math.pi / 2 + sx * (RIVET_SPACING / 2) / RB
        for r_base, sign in ((RB + BRACKET_T, 1), (RB - WALL_T, -1)):
            c = (r_base * math.cos(ang), r_base * math.sin(ang), zc)
            out = (sign * math.cos(ang), sign * math.sin(ang), 0.0)
            t1 = (-math.sin(ang), math.cos(ang), 0.0)
            rings = []
            for j in range(4):
                el = math.radians(90 * j / 4)
                rr, hh = RIVET_R * math.cos(el), 0.0012 * math.sin(el)
                rings.append([bm.verts.new((c[0] + out[0] * hh + rr * math.cos(2 * math.pi * k / 12) * t1[0],
                                            c[1] + out[1] * hh + rr * math.cos(2 * math.pi * k / 12) * t1[1],
                                            c[2] + rr * math.sin(2 * math.pi * k / 12))) for k in range(12)])
            top = bm.verts.new((c[0] + out[0] * 0.0012, c[1] + out[1] * 0.0012, c[2]))
            for a, b in zip(rings[:-1], rings[1:]):
                for k in range(12):
                    bm.faces.new((a[k], a[(k + 1) % 12], b[(k + 1) % 12], b[k]))
            for k in range(12):
                bm.faces.new((rings[-1][k], rings[-1][(k + 1) % 12], top))
            bm.faces.new(rings[0])
    return mesh_object(name, bm)


def material(name, color, metallic, rough, coat=0.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    if coat and "Coat Weight" in b.inputs:
        b.inputs["Coat Weight"].default_value = coat
        b.inputs["Coat Roughness"].default_value = 0.08
    return m


def hull_proxy(name, pts, parent):
    bm = bmesh.new()
    vs = [bm.verts.new(p) for p in pts]
    bmesh.ops.convex_hull(bm, input=vs)
    ob = mesh_object(name, bm, smooth=False)
    ob["real2sim_collision_proxy"] = True
    ob["real2sim_collision_approximation"] = "convexHull"
    ob.hide_render = True
    ob.display_type = "WIRE"
    ob.parent = parent
    return ob


def collision_proxies(parent):
    """Explicit compound convex pieces that follow the material volume (same sheet thickness as the visual shell, no
    inflation): floor disc, then one convex wedge per sector for each band of the profile, plus boxes along the wire.
    Sector polygons are circumscribed (flat faces touch the true circle), so the cavity is never narrower than modelled."""
    grow = 1.0 / math.cos(math.pi / N_COL)

    def ring_pt(r, z, k):
        a = 2 * math.pi * k / N_COL
        return (r * grow * math.cos(a), r * grow * math.sin(a), z)

    rf = RB - CORNER_R
    hull_proxy("col_floor", [ring_pt(rf, z, k) for k in range(N_COL) for z in (0.0, FLOOR_T)], parent)
    outer, inner = outer_stations(2, 2), inner_stations(2, 2)
    outer[-1] = (RO, H)                       # top band includes the rolled bead
    inner[-1] = (RO - 2 * BEAD_R, H)
    for j in range(len(outer) - 1):
        if abs(outer[j][0] - outer[j + 1][0]) < 1e-9 and abs(outer[j][1] - outer[j + 1][1]) < 1e-9:
            continue
        for k in range(N_COL):
            pts = []
            for jj in (j, j + 1):
                for kk in (k, k + 1):
                    pts.append(ring_pt(outer[jj][0], outer[jj][1], kk))
                    pts.append(ring_pt(inner[jj][0], inner[jj][1], kk))
            hull_proxy(f"col_shell_{j}_{k:02d}", pts, parent)
    # handle: one box (square section = wire diameter) per straight run of a coarse centre line
    path = handle_path(smooth=0, tip_steps=4)
    frames = path_frames(path)
    w = WIRE_D / 2
    for i in range(len(path) - 1):
        pts = []
        for p, (n1, n2) in ((path[i], frames[i]), (path[i + 1], frames[i + 1])):
            for s1 in (-w, w):
                for s2 in (-w, w):
                    pts.append(tuple(p[k] + s1 * n1[k] + s2 * n2[k] for k in range(3)))
        hull_proxy(f"col_handle_{i:02d}", pts, parent)
    half = BRACKET_W / 2 / RB
    nb = 6                                   # short sectors so the hull chord never cuts through the wall into the cavity
    for i in range(nb):
        pts = []
        for a in (math.pi / 2 - half + 2 * half * i / nb, math.pi / 2 - half + 2 * half * (i + 1) / nb):
            for d in (WALL_T * 0.5, BRACKET_T + WIRE_D + 0.001):
                for z in (BRACKET_Z0, BRACKET_Z1):
                    pts.append(((RB + d) * math.cos(a), (RB + d) * math.sin(a), z))
        hull_proxy(f"col_bracket_{i}", pts, parent)


def build_scene():
    s = bpy.context.scene
    s["real2sim_asset_kind"] = "rigid"
    s["real2sim_front_axis"] = "+Y"     # the handle points along +Y
    s["real2sim_up_axis"] = "+Z"
    s["real2sim_units"] = "m"
    s["real2sim_mass_kg"] = MASS_KG
    s["real2sim_friction"] = FRICTION
    s["real2sim_enable_ccd"] = True      # 1 mm walls: keep fast bodies (dropped tin) from tunnelling; CPU PhysX only

    # colours: green taken from left wrist f451/f541 relative to the table in the same frame, scaled to the top camera
    green = material("pot_green_enamel", (0.11, 0.20, 0.08), 0.0, 0.42, coat=0.15)
    black = material("pot_nonstick_black", (0.012, 0.014, 0.016), 0.0, 0.22)
    steel = material("pot_polished_rim", (0.80, 0.81, 0.82), 1.0, 0.18)
    wire = material("pot_handle_steel", (0.72, 0.73, 0.75), 1.0, 0.22)

    body = lathe("pot_body", shell_profile(), ["out", "rim", "in"])
    for m in (green, steel, black):
        body.data.materials.append(m)
    body["real2sim_collision"] = False

    handle = tube("pot_handle_wire", handle_path(), WIRE_D / 2)
    handle.data.materials.append(wire)
    bracket = bracket_mesh("pot_handle_bracket")
    bracket.data.materials.append(wire)
    rivets = rivets_mesh("pot_rivets")
    rivets.data.materials.append(wire)
    for ob in (handle, bracket, rivets):
        ob.parent = body
        ob["real2sim_collision"] = False

    collision_proxies(body)
