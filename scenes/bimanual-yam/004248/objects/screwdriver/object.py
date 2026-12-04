"""Small Phillips screwdriver, episode bimanual-yam/004248: red handle with black soft-grip inserts and raised-dot
grip panels, chrome shank, black tip. One rigid body. Long axis = Y (tip at +Y), lying on one of its two grip flats.

Angles are measured about the long axis from +Z towards +X. Layout around the handle (2-fold symmetric, see report):
dot panel on a flat at 0 and 180 deg, pair of black inserts at 60 and 240 deg, plain dot strip at 120 and 300 deg.
Absolute scale is PROVISIONAL (no metric calibration): HANDLE_L is a prior for a small screwdriver, every other
length is a measured proportion of it.
"""
import math

import bmesh
import bpy

# ---------------------------------------------------------------- dimensions (metres)
FIT = 1.042                 # grind.scene.layout: outline fit of the attempt-002 model in the calibrated head camera (frame 0), +- 0.02
HANDLE_L = 0.100 * FIT      # red handle, rear dome to front rim: prior 100 mm times the fitted factor; everything below scales with it
K = HANDLE_L / 0.100        # scale factor applied to the small feature sizes
SHANK_EXPOSED = 0.50 * HANDLE_L   # front rim of handle to tip end; 0.505 in the top-camera crop
SHANK_D = 0.050 * HANDLE_L        # 0.045 of handle length in left frame 150 (4.5 px), rounded up to a 5 mm rod
TIP_BLACK_L = 0.28 * SHANK_EXPOSED  # black-oxide zone, 0.28-0.30 of the exposed shank in left frames 0 and 150
TIP_TAPER_L = 0.0050 * K          # length of the Phillips cross taper (assumed; the tip reads blunt in every view)
TIP_END_R = 0.0009 * K            # blunt point
TIP_WING = 0.42                   # core radius / wing radius of the Phillips cross (standard-ish; not resolved)
FERRULE_R = 0.0076 * K            # black collar at the front face, about 0.8 of the flare diameter (right frame 466)
FERRULE_L = 0.0030 * K

# handle profile: (s / HANDLE_L from the rear, circumscribed radius / HANDLE_L); left frame 150 side view, 660 px long
PROFILE = [(0.00, 0.126), (0.05, 0.131), (0.10, 0.142), (0.18, 0.153), (0.28, 0.158), (0.38, 0.154), (0.48, 0.143),
           (0.57, 0.127), (0.65, 0.109), (0.72, 0.094), (0.79, 0.086), (0.85, 0.089), (0.90, 0.100), (0.94, 0.107),
           (0.975, 0.106), (1.00, 0.095)]
REAR_DOME = 0.06            # the rear end is an elliptical dome over this fraction of the length
REAR_CAP_S = 0.026          # black end cap covers the dome out to 0.8 of the rear diameter (left frames 0, 150)

ANG_PANEL = (0.0, 180.0)    # deg; flats with the outlined dot panel (down / up when lying)
ANG_INSERT = (63.0, 243.0)  # deg; black soft-grip inserts, 58 deg from the panel in left frame 286
ANG_STRIP = (120.0, 300.0)  # deg; plain dot strips, about -50..-55 deg from the panel in left frame 286

FLAT_F = 0.08               # flat depth as a fraction of the local radius (INFERRED: gives a 23 deg half-width = panel width)
PANEL_S = (0.08, 0.69)      # panel extent along the handle (left frame 286: 0.31..0.92 from the front)
PANEL_HW = (0.0062 * K, 0.0050 * K)   # half-width at the rear lobe / front lobe (55 px of 140 px wide in frame 286)
PANEL_WAIST = (0.42, 0.0016 * K)      # position and depth of the pinch that makes the outline peanut shaped
RIDGE_W, RIDGE_H = 0.0009 * K, 0.00035 * K   # raised outline of the panel (reads as a ridge in left frames 226/256)

INSERTS = [(0.16, 0.44, 0.0055 * K), (0.48, 0.67, 0.0060 * K)]   # (s0, s1, half-width): left frame 150
INSERT_DEPTH = 0.0010 * K   # recess depth below the rim (assumed; recess visible, depth not measurable)
INSERT_RIM_W, INSERT_RIM_H = 0.0014 * K, 0.0005 * K   # raised red lip around each insert (light rim in frames 0/150, bulge in the frame 286 outline)

STRIP_S = (0.17, 0.64)      # dot strip extent (left frame 0: dots under the inserts)
STRIP_COLS = 3
DOT_PITCH_S, DOT_PITCH_A = 0.0025 * K, 0.0023 * K   # about 22 rows over the panel, 5 columns in the wide lobe (frame 286)
DOT_R, DOT_H = 0.00080 * K, 0.00065 * K

FLUTE_S = (0.64, 0.93)      # the four V-shaped thumb flutes open from a point at the first value to full width at the second
FLUTE_D = 0.0014 * K        # depth at the flare (one flute seen in frames 256/286/331; the other three ASSUMED)

MASS_KG = 0.055 * FIT ** 3             # ASSUMED: typical 5x50 mm screwdriver with a 100 mm PP/TPR handle (about 14 g steel + 40 g handle) (at the 100 mm prior; volume scales with FIT^3)
FRICTION = 0.7              # ASSUMED: soft TPR grip on laminate / polypropylene tray

N_S, N_T = 260, 240         # handle mesh resolution


# ---------------------------------------------------------------- handle surface
def _spline(pts, x):
    """Catmull-Rom through (x, y) control points."""
    if x <= pts[0][0]:
        return pts[0][1]
    if x >= pts[-1][0]:
        return pts[-1][1]
    i = max(j for j in range(len(pts) - 1) if pts[j][0] <= x)
    p0, p1, p2, p3 = pts[max(i - 1, 0)], pts[i], pts[i + 1], pts[min(i + 2, len(pts) - 1)]
    t = (x - p1[0]) / (p2[0] - p1[0])
    m1 = (p2[1] - p0[1]) / (p2[0] - p0[0]) * (p2[0] - p1[0])
    m2 = (p3[1] - p1[1]) / (p3[0] - p1[0]) * (p2[0] - p1[0])
    return ((2 * t**3 - 3 * t**2 + 1) * p1[1] + (t**3 - 2 * t**2 + t) * m1
            + (-2 * t**3 + 3 * t**2) * p2[1] + (t**3 - t**2) * m2)


def _smooth(a, b, x):
    t = min(1.0, max(0.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


def radius(u):
    """Circumscribed handle radius (m) at fraction u of the handle length from the rear."""
    r = _spline(PROFILE, u) * HANDLE_L
    if u < REAR_DOME:
        r *= math.sqrt(max(0.0, 1 - (1 - u / REAR_DOME) ** 2))
    return r


def _dang(t, c):
    return (t - c + math.pi) % (2 * math.pi) - math.pi


def panel_halfwidth(u):
    """Half-width (arc length, m) of the peanut-shaped dot panel at u, or 0 outside it."""
    a, b = PANEL_S
    if not a < u < b:
        return 0.0
    t = (u - a) / (b - a)
    w = PANEL_HW[0] + (PANEL_HW[1] - PANEL_HW[0]) * t
    w -= PANEL_WAIST[1] * math.exp(-(((u - PANEL_WAIST[0]) / 0.07) ** 2))
    e = min(u - a, b - u) * HANDLE_L / (1.1 * w)          # rounded ends
    return w * (math.sqrt(1 - (1 - e) ** 2) if e < 1 else 1.0)


def insert_sd(u, arc):
    """Signed distance (m, negative inside) to the nearest black insert outline; arc is measured from the insert axis."""
    best = 1.0
    for s0, s1, hw in INSERTS:
        x = u * HANDLE_L
        a, b = s0 * HANDLE_L + hw, s1 * HANDLE_L - hw
        dx = max(a - x, 0.0, x - b)
        best = min(best, math.hypot(dx, arc) - hw)
    return best


def flat_fraction(u):
    return FLAT_F * _smooth(PANEL_S[0] - 0.06, PANEL_S[0] + 0.04, u) * (1 - _smooth(PANEL_S[1] - 0.04, PANEL_S[1] + 0.08, u))


def surface(u, th, detail=True, flat_allow=0.0):
    """Handle radius at (u, th). Returns (r, is_black)."""
    big = radius(u)
    r = big
    ff = flat_fraction(u)
    for c in ANG_PANEL:
        d = _dang(th, math.radians(c))
        if abs(d) < 1.2 and ff > 0:
            r = min(r, (big * (1 - ff) + flat_allow) / math.cos(d))
    if not detail:
        return r, False
    g = _smooth(FLUTE_S[0], FLUTE_S[1], u)
    if g > 0:
        d = abs(_dang(2 * th, 0.0)) / 2                 # angle to the nearest flute axis (0, 90, 180, 270 deg)
        w = math.radians(45) * (0.15 + 0.85 * g)
        if d < w:
            r -= FLUTE_D * g * math.cos(math.pi / 2 * d / w) ** 1.5
    black = u < REAR_CAP_S
    for c in ANG_INSERT:
        sd = insert_sd(u, _dang(th, math.radians(c)) * big)
        if sd < INSERT_RIM_W:
            r += INSERT_RIM_H * (1 - _smooth(0.0, INSERT_RIM_W, sd))
        if sd < 0:
            r -= INSERT_DEPTH * _smooth(0.0, 0.0009 * K, -sd)
            black = True
    for c in ANG_PANEL:
        hw = panel_halfwidth(u)
        g = hw - abs(_dang(th, math.radians(c)) * big)
        if hw > 0 and 0 < g < RIDGE_W:
            r += RIDGE_H * math.sin(math.pi * g / RIDGE_W)
    return r, black


def xyz(u, th, r):
    return (r * math.sin(th), (u - 0.5) * HANDLE_L - SHANK_EXPOSED / 2, r * math.cos(th))


# ---------------------------------------------------------------- mesh helpers
def lathe(name, rings, n_t, mats=None, smooth=True):
    """rings: list of (y, r) or (y, callable(th) -> r). Closed with fans at both ends."""
    bm = bmesh.new()
    loops = []
    for y, r in rings:
        loop = []
        for j in range(n_t):
            th = 2 * math.pi * j / n_t
            rr = r(th) if callable(r) else r
            loop.append(bm.verts.new((rr * math.sin(th), y, rr * math.cos(th))))
        loops.append(loop)
    for a, b in zip(loops, loops[1:]):
        for j in range(n_t):
            bm.faces.new((a[j], a[(j + 1) % n_t], b[(j + 1) % n_t], b[j]))
    for loop, y in ((loops[0], rings[0][0]), (loops[-1], rings[-1][0])):
        c = bm.verts.new((0, y, 0))
        for j in range(n_t):
            bm.faces.new((c, loop[j], loop[(j + 1) % n_t]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    me = bpy.data.meshes.new(name)
    bm.to_mesh(me)
    bm.free()
    for p in me.polygons:
        p.use_smooth = smooth
    ob = bpy.data.objects.new(name, me)
    bpy.context.collection.objects.link(ob)
    for m in mats or []:
        me.materials.append(m)
    return ob


def u_samples():
    us = [REAR_DOME * (1 - math.cos(math.pi / 2 * i / 14)) for i in range(1, 15)]
    us += [REAR_DOME + (1 - REAR_DOME) * i / N_S for i in range(1, N_S + 1)]
    return us


def build_handle(red, black):
    bm = bmesh.new()
    us = u_samples()
    grid, flags = [], []
    for u in us:
        row, frow = [], []
        for j in range(N_T):
            th = 2 * math.pi * j / N_T
            r, b = surface(u, th)
            row.append(bm.verts.new(xyz(u, th, r)))
            frow.append(b)
        grid.append(row)
        flags.append(frow)
    faces_black = []
    for i in range(len(us) - 1):
        for j in range(N_T):
            k = (j + 1) % N_T
            f = bm.faces.new((grid[i][j], grid[i][k], grid[i + 1][k], grid[i + 1][j]))
            if sum((flags[i][j], flags[i][k], flags[i + 1][k], flags[i + 1][j])) >= 2:
                faces_black.append(f)
    pole = bm.verts.new(xyz(0.0, 0.0, 0.0))
    for j in range(N_T):
        faces_black.append(bm.faces.new((pole, grid[0][(j + 1) % N_T], grid[0][j])))
    front = bm.verts.new(xyz(1.0, 0.0, 0.0))
    for j in range(N_T):
        bm.faces.new((front, grid[-1][j], grid[-1][(j + 1) % N_T]))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in faces_black:
        f.material_index = 1
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new("screwdriver_handle")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(red)
    me.materials.append(black)
    ob = bpy.data.objects.new("screwdriver_handle", me)
    bpy.context.collection.objects.link(ob)
    return ob


def dot_positions():
    """(u, th) of every raised dot: outlined panels on the flats and plain strips."""
    out = []
    n = int((PANEL_S[1] - PANEL_S[0]) * HANDLE_L / DOT_PITCH_S) + 1
    for c in ANG_PANEL:
        for i in range(n):
            u = PANEL_S[0] + (i + 0.5) * DOT_PITCH_S / HANDLE_L
            hw = panel_halfwidth(u) - RIDGE_W - DOT_R - 0.0002 * K
            for k in range(-3, 4):
                if abs(k * DOT_PITCH_A) <= hw:
                    out.append((u, math.radians(c) + k * DOT_PITCH_A / radius(u)))
    n = int((STRIP_S[1] - STRIP_S[0]) * HANDLE_L / DOT_PITCH_S) + 1
    for c in ANG_STRIP:
        for i in range(n):
            u = STRIP_S[0] + (i + 0.5) * DOT_PITCH_S / HANDLE_L
            for k in range(STRIP_COLS):
                a = (k - (STRIP_COLS - 1) / 2) * DOT_PITCH_A
                out.append((u, math.radians(c) + a / radius(u)))
    return out


def build_dots(red):
    bm = bmesh.new()
    seg = 8
    for u, th in dot_positions():
        r0, _ = surface(u, th)
        du = 1e-3
        slope = (surface(u + du, th)[0] - surface(u - du, th)[0]) / (2 * du * HANDLE_L)
        nrm = (math.sin(th), -slope, math.cos(th))
        ln = math.sqrt(sum(c * c for c in nrm))
        nrm = tuple(c / ln for c in nrm)
        ta = (math.cos(th), 0.0, -math.sin(th))
        tb = (nrm[1] * ta[2] - nrm[2] * ta[1], nrm[2] * ta[0] - nrm[0] * ta[2], nrm[0] * ta[1] - nrm[1] * ta[0])
        p = xyz(u, th, r0)
        rings = []
        for rad, h in ((1.0, -0.0002 * K), (0.92, 0.45 * DOT_H), (0.6, 0.85 * DOT_H)):
            rings.append([bm.verts.new(tuple(p[i] + nrm[i] * h + DOT_R * rad * (ta[i] * math.cos(2 * math.pi * q / seg)
                                                                              + tb[i] * math.sin(2 * math.pi * q / seg))
                                             for i in range(3))) for q in range(seg)])
        top = bm.verts.new(tuple(p[i] + nrm[i] * DOT_H for i in range(3)))
        for a, b in zip(rings, rings[1:]):
            for q in range(seg):
                bm.faces.new((a[q], a[(q + 1) % seg], b[(q + 1) % seg], b[q]))
        for q in range(seg):
            bm.faces.new((rings[-1][q], rings[-1][(q + 1) % seg], top))
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    for f in bm.faces:
        f.smooth = True
    me = bpy.data.meshes.new("screwdriver_grip_dots")
    bm.to_mesh(me)
    bm.free()
    me.materials.append(red)
    ob = bpy.data.objects.new("screwdriver_grip_dots", me)
    bpy.context.collection.objects.link(ob)
    return ob


def material(name, color, metallic, rough):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1)
    b.inputs["Metallic"].default_value = metallic
    b.inputs["Roughness"].default_value = rough
    return m


def build_scene():
    s = bpy.context.scene
    s["real2sim_asset_kind"] = "rigid"
    s["real2sim_front_axis"] = "+Y"      # the tip points along +Y
    s["real2sim_up_axis"] = "+Z"
    s["real2sim_units"] = "m"
    s["real2sim_mass_kg"] = MASS_KG
    s["real2sim_friction"] = FRICTION
    s["real2sim_enable_ccd"] = True      # 5 mm shank / 28 mm handle: thin for a 2 m/s drop at 10 ms steps

    # colours: top camera frame 0 reads the handle as sRGB (168, 74, 78) under its cool cast; slightly more saturated albedo
    red = material("handle_red_plastic", (0.55, 0.03, 0.025), 0.0, 0.40)
    black = material("grip_black_rubber", (0.018, 0.018, 0.02), 0.0, 0.65)
    steel = material("shank_chrome_steel", (0.75, 0.76, 0.78), 1.0, 0.22)
    oxide = material("tip_black_oxide", (0.03, 0.03, 0.032), 0.7, 0.5)

    y_front = HANDLE_L / 2 - SHANK_EXPOSED / 2          # front rim of the red handle
    y_tip = y_front + SHANK_EXPOSED
    y_black = y_tip - TIP_BLACK_L
    y_taper = y_tip - TIP_TAPER_L
    rs = SHANK_D / 2

    handle = build_handle(red, black)
    dots = build_dots(red)
    dots["real2sim_detail"] = True
    ferrule = lathe("screwdriver_ferrule", [(y_front - 0.001, FERRULE_R), (y_front + FERRULE_L - 0.0006 * K, FERRULE_R),
                                            (y_front + FERRULE_L, FERRULE_R - 0.0006 * K)], 48, [black])
    shank = lathe("screwdriver_shank", [(y_front, rs), (y_black, rs)], 32, [steel])

    def cross(t):
        core = rs + (TIP_END_R - rs) * t
        k = _smooth(0.0, 0.3, t)
        return lambda th: core * (1 - (1 - TIP_WING) * k * (1 - abs(math.cos(2 * th)) ** 3))

    rings = [(y_black, rs), (y_taper, rs)] + [(y_taper + TIP_TAPER_L * i / 14, cross(i / 14)) for i in range(1, 15)]
    tip = lathe("screwdriver_phillips_tip", rings, 64, [oxide])

    parts = [dots, ferrule, shank, tip]

    # ---- collision: explicit convex pieces (the neck is concave, so the handle is sliced along its length)
    cuts = [0.0, 0.10, 0.28, 0.48, 0.64, 0.79, 0.93, 1.0]
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):
        rr = []
        for q in range(5):
            u = max(a + (b - a) * q / 4, 0.004)
            rr.append(((u - 0.5) * HANDLE_L - SHANK_EXPOSED / 2,
                       (lambda th, u=u: surface(u, th, detail=False, flat_allow=DOT_H)[0])))
        p = lathe(f"collision_handle_{i}", rr, 48, smooth=False)
        parts.append(p)
    parts.append(lathe("collision_ferrule", [(y_front, FERRULE_R), (y_front + FERRULE_L, FERRULE_R)], 24, smooth=False))
    parts.append(lathe("collision_shank", [(y_front, rs), (y_taper, rs), (y_tip, TIP_END_R)], 16, smooth=False))
    for p in parts:
        if p.name.startswith("collision_"):
            p["real2sim_collision_proxy"] = True
            p["real2sim_collision_approximation"] = "convexHull"
            p.hide_render = True
            p.display_type = "WIRE"
        else:
            p["real2sim_collision"] = False
    handle["real2sim_collision"] = False

    # rest on z = 0: the lowest points are the dot tops on the lower flat
    u_low = max((radius(u) * (1 - flat_fraction(u)), u) for u in [i / 200 for i in range(1, 200)])[0]
    lift = max(u_low + DOT_H, max(radius(i / 200) * abs(math.cos(math.radians(a)))
                                  for i in range(1, 200) for a in (0,)) * 0 + u_low + DOT_H)
    handle.location = (0, 0, lift)
    for p in parts:
        p.parent = handle
