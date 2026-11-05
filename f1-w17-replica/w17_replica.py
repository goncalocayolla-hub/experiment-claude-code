"""
Mercedes-AMG F1 W17 (2026) - Kimi Antonelli #12 - procedural 3D replica.
STANDALONE single-file version (body generator + scene + renderer).

HOW TO RUN
----------
1) Install the dependencies (once).  bpy = Blender as a Python module.
   bpy 5.x needs Python 3.13; bpy 4.x needs Python 3.11.  The easiest route:

       conda create -n f1 python=3.13 -y
       conda activate f1
       pip install bpy numpy scikit-image

2) Run it from that environment (terminal / Anaconda Prompt):

       python w17_replica.py                       # quick hero render (1280x720)
       python w17_replica.py --views hero side rear front top detail track --res 1920 1080 --samples 160
       python w17_replica.py --glb w17.glb --views # export the 3D model only, no render
       python w17_replica.py --save-blend w17.blend --views   # open in Blender afterwards

   Images are written to a "renders" folder next to this file.
   In Spyder: select the "f1" environment as the Python interpreter
   (Preferences > Python interpreter; it needs `pip install spyder-kernels` there),
   then Run > Configuration per file > command line options to pass arguments.

Rendering is CPU path tracing: ~1-6 min per image at 1280x720 on a laptop.
"""
import sys

_missing = []
for _mod, _pip in (("numpy", "numpy"), ("skimage", "scikit-image"), ("bpy", "bpy")):
    try:
        __import__(_mod)
    except ImportError:
        _missing.append(_pip)
if _missing:
    raise SystemExit(
        "\nMissing packages: " + ", ".join(_missing) +
        f"\nYou are running Python {sys.version.split()[0]} ({sys.executable})."
        "\nInstall with:   pip install " + " ".join(_missing) +
        "\nNote: 'bpy' 5.x requires Python 3.13 (bpy 4.x requires 3.11). If pip cannot find bpy,"
        "\ncreate an environment:  conda create -n f1 python=3.13 -y && conda activate f1"
        "\n                        pip install bpy numpy scikit-image\n")

import numpy as np
from skimage import measure


# ======================================================================
# PART 1 - bodywork signed-distance field (formerly sdf_body.py)
# ======================================================================


# ---------------------------------------------------------------- SDF helpers
def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0.0, 1.0)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def rbox2(py, pz, hw, hh, r):
    """2-D rounded rectangle, centred, half sizes hw/hh, corner radius r."""
    r = np.minimum(r, np.minimum(hw, hh) * 0.98)
    qy = np.abs(py) - (hw - r)
    qz = np.abs(pz) - (hh - r)
    out = np.sqrt(np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qy, qz), 0) - r


def rbox3(X, Y, Z, c, h, r):
    qx = np.abs(X - c[0]) - (h[0] - r)
    qy = np.abs(Y - c[1]) - (h[1] - r)
    qz = np.abs(Z - c[2]) - (h[2] - r)
    out = np.sqrt(np.maximum(qx, 0) ** 2 + np.maximum(qy, 0) ** 2 + np.maximum(qz, 0) ** 2)
    return out + np.minimum(np.maximum(qx, np.maximum(qy, qz)), 0) - r


def loft(x1, Y, Z, table, kcap, mode="cz"):
    """table rows: x, a, b, c, d, r.
    mode 'cz'  : (x, cz, hw, hh, r)          centred on y=0
    mode 'pod' : (x, cy, hw, ztop, zbot, r)  offset section (sidepod)"""
    t = np.array(sorted(table, key=lambda row: row[0]), dtype=np.float64)
    xs = t[:, 0]
    P = [np.interp(x1, xs, t[:, i])[:, None, None] for i in range(1, t.shape[1])]
    X = x1[:, None, None]
    if mode == "cz":
        cz, hw, hh, r = P
        d = rbox2(Y, Z - cz, hw, hh, r)
    else:
        cy, hw, zt, zb, r = P
        d = rbox2(Y - cy, Z - (zt + zb) / 2, hw, (zt - zb) / 2, r)
    d = smax(d, X - xs.max(), kcap)
    d = smax(d, xs.min() - X, kcap)
    return d


# ---------------------------------------------------------------- geometry
# Monocoque + nose.  x, cz, hw, hh, r
TUB = [
    (0.84, 0.212, 0.030, 0.022, 0.020),
    (0.76, 0.214, 0.064, 0.042, 0.036),
    (0.50, 0.248, 0.082, 0.060, 0.048),
    (0.20, 0.300, 0.108, 0.100, 0.058),
    (-0.10, 0.360, 0.140, 0.140, 0.070),
    (-0.45, 0.370, 0.185, 0.225, 0.085),
    (-0.85, 0.370, 0.228, 0.290, 0.090),
    (-1.30, 0.370, 0.250, 0.292, 0.090),
    (-1.70, 0.360, 0.240, 0.282, 0.090),
    (-2.00, 0.340, 0.200, 0.260, 0.090),
]
# Engine cover spine + airbox (roll hoop top ~0.95 m, the regulation max height)
EC_UP = [
    (-1.53, 0.700, 0.085, 0.090, 0.060),
    (-1.70, 0.790, 0.120, 0.160, 0.080),
    (-1.95, 0.770, 0.125, 0.165, 0.080),
    (-2.30, 0.665, 0.115, 0.160, 0.075),
    (-2.70, 0.555, 0.095, 0.130, 0.065),
    (-3.10, 0.455, 0.075, 0.100, 0.055),
    (-3.45, 0.385, 0.055, 0.070, 0.045),
]
# Lower engine cover / coke-bottle body
EC_LOW = [
    (-1.80, 0.360, 0.235, 0.280, 0.09),
    (-2.30, 0.330, 0.215, 0.245, 0.09),
    (-2.80, 0.290, 0.155, 0.200, 0.08),
    (-3.20, 0.270, 0.105, 0.160, 0.07),
    (-3.50, 0.270, 0.075, 0.120, 0.06),
]
# Sidepods: short, high inlet, deep undercut, steep downwash ramp.
# x, cy, hw, ztop, zbot, r
POD = [
    (-0.98, 0.435, 0.168, 0.625, 0.455, 0.050),
    (-1.20, 0.452, 0.190, 0.635, 0.350, 0.070),
    (-1.55, 0.440, 0.200, 0.600, 0.215, 0.085),
    (-1.95, 0.390, 0.182, 0.530, 0.120, 0.085),
    (-2.35, 0.310, 0.140, 0.440, 0.090, 0.075),
    (-2.75, 0.220, 0.090, 0.360, 0.090, 0.060),
    (-3.05, 0.160, 0.060, 0.310, 0.100, 0.050),
]
# Gearbox fairing + rear impact structure
CRASH = [
    (-3.30, 0.300, 0.070, 0.080, 0.040),
    (-3.70, 0.305, 0.060, 0.068, 0.035),
    (-4.00, 0.310, 0.042, 0.050, 0.025),
]

COCKPIT = dict(c=(-1.27, 0.0, 0.86), h=(0.355, 0.200, 0.360), r=0.06)
INLET = dict(c=(-1.13, 0.440, 0.537), h=(0.170, 0.142, 0.064), r=0.052)
AIRBOX = dict(c=(-1.62, 0.0, 0.858), h=(0.120, 0.070, 0.070), r=0.066)


def body_sdf(x1, Y, Z):
    X = x1[:, None, None]
    tub = loft(x1, Y, Z, TUB, 0.02)
    ecu = loft(x1, Y, Z, EC_UP, 0.06)
    ecl = loft(x1, Y, Z, EC_LOW, 0.04)
    pod = loft(x1, Y, Z, POD, 0.035, mode="pod")
    crash = loft(x1, Y, Z, CRASH, 0.015)
    # front-wing pylons (thin plates under the nose)
    pyl = rbox3(X, Y, Z, (0.80, 0.055, 0.150), (0.075, 0.006, 0.055), 0.004)

    d = smin(tub, ecu, 0.05)
    d = smin(d, ecl, 0.08)
    d = smin(d, pod, 0.07)
    d = smin(d, crash, 0.04)
    d = smin(d, pyl, 0.012)
    d = smax(d, -rbox3(X, Y, Z, **COCKPIT), 0.025)
    d = smax(d, -rbox3(X, Y, Z, **INLET), 0.012)
    d = smax(d, -rbox3(X, Y, Z, **AIRBOX), 0.015)
    return d


def build_body_sdf(h=0.004):
    xs = np.arange(-4.06, 0.90, h)
    ys = np.arange(0.0, 0.76, h)
    zs = np.arange(0.0, 1.02, h)
    Y = ys[None, :, None]
    Z = zs[None, None, :]
    vol = np.empty((len(xs), len(ys), len(zs)), dtype=np.float32)
    step = 48
    for i in range(0, len(xs), step):
        vol[i:i + step] = body_sdf(xs[i:i + step], Y, Z)
    verts, faces, normals, _ = measure.marching_cubes(vol, 0.0, spacing=(h, h, h))
    verts += np.array([xs[0], ys[0], zs[0]])
    # mirror to the right-hand side
    vm = verts * np.array([1, -1, 1])
    nm = normals * np.array([1, -1, 1])
    fm = faces[:, ::-1] + len(verts)
    V = np.vstack([verts, vm])
    N = np.vstack([normals, nm])
    F = np.vstack([faces, fm])
    return V, F, -N  # marching_cubes normals point to increasing field (outward = +sdf) -> flip handled by caller


def inside_box(P, c, hsz, pad=0.012):
    return np.all(np.abs(P - np.array(c)) <= np.array(hsz) + pad, axis=1)


# ---------------------------------------------------------------- livery
# Silver/black boundary ("flow line"): silver above, black below.
FLOW_X = [-4.2, -3.0, -2.4, -1.8, -1.2, -0.6, 0.0, 0.9]
FLOW_Z = [0.80, 0.700, 0.640, 0.565, 0.475, 0.385, 0.290, 0.170]


def livery_fields(V):
    """Per-vertex signed fields (metres) used by the paint shader.
    d_silver > 0 : silver paint, d_teal > 0 : Petronas teal pin-line."""
    x, y, z = V[:, 0], np.abs(V[:, 1]), V[:, 2]
    T = np.interp(x, FLOW_X, FLOW_Z) + 0.012 * np.sin(x * 2.3)
    d_silver = z - T
    d_teal = 0.0055 - np.abs(z - (T - 0.019))
    # second, thinner teal line sweeping down the sidepod flank
    d_teal = np.maximum(d_teal, 0.0028 - np.abs(z - (T - 0.040)))

    # AMG-style diagonal black stripes over the upper sidepods
    region = (x < -1.13) & (x > -1.83) & (y > 0.27) & (d_silver > 0)
    u = x + 0.42 * y
    period, width = 0.165, 0.062
    ph = np.mod(u, period) - period / 2
    d_stripe = width / 2 - np.abs(ph)
    stripe = region & (d_stripe > -0.01)
    d_silver = np.where(stripe, np.minimum(d_silver, -d_stripe), d_silver)

    # interiors are always black
    P = np.column_stack([x, y, z])
    black = (inside_box(P, INLET["c"], INLET["h"]) |
             inside_box(P, COCKPIT["c"], (COCKPIT["h"][0], COCKPIT["h"][1], 0.33), 0.0) |
             inside_box(P, AIRBOX["c"], AIRBOX["h"]))
    # keep a silver rim on the cockpit edge
    d_silver = np.where(black & (z < 0.62), -0.05, d_silver)
    d_teal = np.where(black, -0.05, d_teal)
    # tail / gearbox black
    d_silver = np.where(x < -3.25, np.minimum(d_silver, -0.05), d_silver)

    # panel shut-lines (nose-to-chassis joint, engine cover split, sidepod panel)
    g1 = np.abs(x - 0.02) * np.where(z > 0.18, 1, 99)
    g2 = np.abs(x - (-2.06 + 0.45 * (z - 0.60))) * np.where((z > 0.30) & (x < -1.80), 1, 99)
    g3 = np.abs(z - (0.34 - 0.10 * (x + 1.3))) * np.where((x < -1.30) & (x > -2.6) & (y > 0.30), 1, 99)
    d_gap = 0.0011 - np.minimum(np.minimum(g1, g2), g3)
    d_gap = np.where(black, -0.05, d_gap)
    return d_silver.astype(np.float32), d_teal.astype(np.float32), d_gap.astype(np.float32)




# ======================================================================
# PART 2 - car parts, materials, environments, rendering
# ======================================================================
import argparse
import math
import os
import sys
import time

import numpy as np
import bpy
from mathutils import Matrix, Vector

HERE = os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else os.getcwd()

def _find_font(cands):
    for c in cands:
        if os.path.exists(c):
            return c
    return None  # Blender's built-in font is used as a fallback


FONT_BOLD = _find_font([
    "/usr/share/fonts/opentype/inter/InterDisplay-Black.otf",
    "C:/Windows/Fonts/ariblk.ttf", "C:/Windows/Fonts/arialbd.ttf",
    "/System/Library/Fonts/Supplemental/Arial Black.ttf", "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
    "/Library/Fonts/Arial Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"])
FONT_ITAL = _find_font([
    "/usr/share/fonts/opentype/inter/InterDisplay-ExtraBoldItalic.otf",
    "C:/Windows/Fonts/arialbi.ttf", "/System/Library/Fonts/Supplemental/Arial Bold Italic.ttf",
    "/Library/Fonts/Arial Bold Italic.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-BoldOblique.ttf"]) or FONT_BOLD

# Wheel geometry (2026)
WB = 3.40
F_R, F_W, F_Y = 0.3525, 0.280, 0.950 - 0.140
R_R, R_W, R_Y = 0.3450, 0.375, 0.950 - 0.1875
RIM_R = 0.2286  # 18 inch


# =========================================================== basic helpers
def srgb(h):
    h = h.lstrip("#")
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(((v + 0.055) / 1.055) ** 2.4 if v > 0.04045 else v / 12.92 for v in c) + (1.0,)


def link(obj, coll=None):
    (coll or bpy.context.scene.collection).objects.link(obj)
    return obj


def mesh_obj(name, V, F, mat=None, smooth=True):
    V = np.asarray(V, dtype=np.float64)
    me = bpy.data.meshes.new(name)
    if F and isinstance(F[0], (list, tuple)) and len({len(f) for f in F}) > 1:
        me.from_pydata(V.tolist(), [], [list(f) for f in F])
    else:
        me.from_pydata(V.tolist(), [], [list(f) for f in F])
    me.validate()
    me.update()
    if smooth:
        me.shade_smooth()
    ob = bpy.data.objects.new(name, me)
    if mat:
        me.materials.append(mat)
    return link(ob)


def add_mod_bevel(ob, w=0.003, seg=2):
    m = ob.modifiers.new("bevel", "BEVEL")
    m.width = w
    m.segments = seg
    m.limit_method = "ANGLE"
    return m


def add_subsurf(ob, lvl=2):
    m = ob.modifiers.new("sub", "SUBSURF")
    m.levels = lvl
    m.render_levels = lvl
    return m


def mirror_y(ob):
    m = ob.modifiers.new("mir", "MIRROR")
    m.use_axis[0] = False
    m.use_axis[1] = True
    m.use_bisect_axis[1] = False
    m.use_clip = False
    return m


def extrude_poly(name, pts2d, axis, offset, thick, mat, bevel=0.002):
    """Closed 2-D polygon extruded along `axis` ('x','y','z').
    pts2d are the two remaining coords in order (for 'y': (x,z))."""
    n = len(pts2d)
    V = []
    for o in (offset - thick / 2, offset + thick / 2):
        for a, b in pts2d:
            if axis == "y":
                V.append((a, o, b))
            elif axis == "x":
                V.append((o, a, b))
            else:
                V.append((a, b, o))
    F = [list(range(n))[::-1], list(range(n, 2 * n))]
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i])
    ob = mesh_obj(name, V, F, mat, smooth=False)
    if bevel:
        add_mod_bevel(ob, bevel, 2)
    return ob


def box(name, c, size, mat, bevel=0.004, rot=(0, 0, 0)):
    sx, sy, sz = (s / 2 for s in size)
    V = [(x, y, z) for x in (-sx, sx) for y in (-sy, sy) for z in (-sz, sz)]
    F = [[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]]
    ob = mesh_obj(name, V, F, mat, smooth=False)
    ob.location = c
    ob.rotation_euler = rot
    if bevel:
        add_mod_bevel(ob, bevel, 3)
    return ob


def catmull(pts, n=12):
    P = [np.array(p, float) for p in pts]
    P = [P[0]] + P + [P[-1]]
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        for t in np.linspace(0, 1, n, endpoint=False):
            out.append(0.5 * ((2 * p1) + (-p0 + p2) * t + (2 * p0 - 5 * p1 + 4 * p2 - p3) * t * t +
                              (-p0 + 3 * p1 - 3 * p2 + p3) * t ** 3))
    out.append(P[-2])
    return np.array(out)


def tube(name, pts, radius, mat, res=6, scale_xy=(1.0, 1.0)):
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.bevel_depth = radius
    cu.bevel_resolution = res
    cu.use_fill_caps = True
    sp = cu.splines.new("POLY")
    sp.points.add(len(pts) - 1)
    for p, q in zip(sp.points, pts):
        p.co = (q[0], q[1], q[2], 1)
    ob = bpy.data.objects.new(name, cu)
    if mat:
        cu.materials.append(mat)
    return link(ob)


def strut(name, p1, p2, chord, thick, mat, n=16):
    """Aerofoil-section suspension member between p1 and p2 (chord ~ along x)."""
    p1, p2 = np.array(p1, float), np.array(p2, float)
    d = p2 - p1
    L = np.linalg.norm(d)
    d /= L
    xax = np.array([1.0, 0, 0])
    a = xax - d * np.dot(xax, d)
    if np.linalg.norm(a) < 1e-4:
        a = np.array([0, 0, 1.0]) - d * d[2]
    a /= np.linalg.norm(a)
    b = np.cross(d, a)
    V, F = [], []
    ang = np.linspace(0, 2 * np.pi, n, endpoint=False)
    for e in (p1, p2):
        for t in ang:
            # teardrop-ish: blunt front, sharper rear
            ca = np.cos(t)
            ch = chord / 2 * (ca if ca > 0 else ca * 1.25)
            V.append(e + a * ch + b * (thick / 2) * np.sin(t) * (1 - 0.35 * (ca < 0) * abs(ca)))
    for i in range(n):
        j = (i + 1) % n
        F.append([i, j, n + j, n + i])
    F.append(list(range(n))[::-1])
    F.append(list(range(n, 2 * n)))
    return mesh_obj(name, V, F, mat, smooth=True)


def lathe(name, prof, mat, seg=96, center=(0, 0, 0)):
    """prof: list of (r, w) closed loop; axis = y."""
    prof = np.asarray(prof)
    m = len(prof)
    V, F = [], []
    for k in range(seg):
        a = 2 * np.pi * k / seg
        for r, w in prof:
            V.append((center[0] + r * np.cos(a), center[1] + w, center[2] + r * np.sin(a)))
    for k in range(seg):
        k2 = (k + 1) % seg
        for i in range(m):
            i2 = (i + 1) % m
            F.append([k * m + i, k * m + i2, k2 * m + i2, k2 * m + i])
    return mesh_obj(name, V, F, mat, smooth=True)


def airfoil(n=28, t=0.10, m=0.06, p=0.40):
    """Inverted (downforce) NACA 4-digit section, closed loop, chord 0..1.
    Returns (u, v) with u along chord, v normal (+ = up)."""
    beta = np.linspace(0, np.pi, n)
    xs = (1 - np.cos(beta)) / 2
    yt = 5 * t * (0.2969 * np.sqrt(xs) - 0.126 * xs - 0.3516 * xs ** 2 + 0.2843 * xs ** 3 - 0.1036 * xs ** 4)
    yc = np.where(xs < p, m / p ** 2 * (2 * p * xs - xs ** 2), m / (1 - p) ** 2 * ((1 - 2 * p) + 2 * p * xs - xs ** 2))
    up = np.column_stack([xs, yc + yt])
    lo = np.column_stack([xs, yc - yt])
    loop = np.vstack([up[::-1], lo[1:-1]])
    loop[:, 1] *= -1  # invert camber -> downforce
    return loop


def wing(name, stations, mat, t=0.10, m=0.06):
    """stations: list of (y, le_x, le_z, chord, aoa_deg).  Trailing edge rises
    with positive AoA (downforce)."""
    af = airfoil(t=t, m=m)
    k = len(af)
    V, F = [], []
    for (y, lx, lz, c, aoa) in stations:
        a = math.radians(aoa)
        dvec = np.array([-math.cos(a), math.sin(a)])
        nvec = np.array([math.sin(a), math.cos(a)])
        for u, v in af:
            px, pz = np.array([lx, lz]) + c * u * dvec + c * v * nvec
            V.append((px, y, pz))
    ns = len(stations)
    for s in range(ns - 1):
        for i in range(k):
            j = (i + 1) % k
            F.append([s * k + i, s * k + j, (s + 1) * k + j, (s + 1) * k + i])
    F.append(list(range(k)))
    F.append(list(range((ns - 1) * k, ns * k))[::-1])
    ob = mesh_obj(name, V, F, mat)
    return ob


def wing_te(st):
    y, lx, lz, c, aoa = st
    a = math.radians(aoa)
    return lx - c * math.cos(a), lz + c * math.sin(a)


def text_mesh(name, body, size, mat, font=FONT_BOLD, extrude=0.0004, spacing=1.0):
    cu = bpy.data.curves.new(name, "FONT")
    cu.body = body
    cu.size = size
    cu.extrude = extrude
    cu.align_x = "CENTER"
    cu.align_y = "CENTER"
    cu.space_character = spacing
    try:
        if font:
            cu.font = bpy.data.fonts.load(font, check_existing=True)
    except Exception:
        pass
    tmp = bpy.data.objects.new(name + "_tmp", cu)
    link(tmp)
    dg = bpy.context.evaluated_depsgraph_get()
    me = bpy.data.meshes.new_from_object(tmp.evaluated_get(dg))
    bpy.data.objects.remove(tmp)
    ob = bpy.data.objects.new(name, me)
    me.materials.clear()
    me.materials.append(mat)
    return link(ob)


def place(ob, loc, xaxis, yaxis):
    x = Vector(xaxis).normalized()
    y = Vector(yaxis).normalized()
    z = x.cross(y)
    M = Matrix((x, y, z)).transposed().to_4x4()
    M.translation = Vector(loc)
    ob.matrix_world = M
    return ob


def shrink_to(ob, target, offset=0.0012):
    # subdivide flat decal so it can follow the curvature
    r = ob.modifiers.new("rem", "REMESH")
    r.mode = "SHARP"
    r.octree_depth = 7
    r.use_remove_disconnected = False
    s = ob.modifiers.new("sw", "SHRINKWRAP")
    s.target = target
    s.wrap_method = "NEAREST_SURFACEPOINT"
    s.wrap_mode = "OUTSIDE_SURFACE"
    s.offset = offset
    return ob


# =========================================================== materials
def new_mat(name):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    return m, m.node_tree.nodes, m.node_tree.links


def principled(nodes, color, metal=0.0, rough=0.4, coat=0.0, coat_rough=0.03, spec=0.5):
    b = nodes.new("ShaderNodeBsdfPrincipled")
    b.inputs["Base Color"].default_value = color
    b.inputs["Metallic"].default_value = metal
    b.inputs["Roughness"].default_value = rough
    b.inputs["Coat Weight"].default_value = coat
    b.inputs["Coat Roughness"].default_value = coat_rough
    b.inputs["Specular IOR Level"].default_value = spec
    return b


def simple_mat(name, color, metal=0.0, rough=0.4, coat=0.0, coat_rough=0.03, emit=None, estr=0.0):
    m, N, L = new_mat(name)
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    b = principled(N, color, metal, rough, coat, coat_rough)
    if emit:
        b.inputs["Emission Color"].default_value = emit
        b.inputs["Emission Strength"].default_value = estr
    L.new(b.outputs[0], out.inputs[0])
    return m


def flake_normal(N, L, strength=0.06, scale=9000.0):
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = scale
    nz.inputs["Detail"].default_value = 0.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = strength
    bump.inputs["Distance"].default_value = 0.0002
    L.new(nz.outputs["Fac"], bump.inputs["Height"])
    return bump


def paint_layers(N, L):
    """Return (silver, black, teal) principled nodes = the W17 paint."""
    silver = principled(N, srgb("#B9BCC0"), metal=1.0, rough=0.24, coat=1.0, coat_rough=0.02)
    bump = flake_normal(N, L)
    L.new(bump.outputs[0], silver.inputs["Normal"])
    black = principled(N, srgb("#070809"), metal=0.0, rough=0.42, coat=0.6, coat_rough=0.12)
    teal = principled(N, srgb("#00A19C"), metal=0.25, rough=0.28, coat=1.0, coat_rough=0.03)
    return silver, black, teal


def attr_mask(N, L, name, sharp=700.0):
    a = N.new("ShaderNodeAttribute")
    a.attribute_type = "GEOMETRY"
    a.attribute_name = name
    mul = N.new("ShaderNodeMath")
    mul.operation = "MULTIPLY_ADD"
    mul.use_clamp = True
    mul.inputs[1].default_value = sharp
    mul.inputs[2].default_value = 0.5
    L.new(a.outputs["Fac"], mul.inputs[0])
    return mul


def body_material():
    m, N, L = new_mat("W17_paint")
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    silver, black, teal = paint_layers(N, L)
    ms = attr_mask(N, L, "d_silver")
    mt = attr_mask(N, L, "d_teal")
    mix1 = N.new("ShaderNodeMixShader")
    L.new(ms.outputs[0], mix1.inputs[0])
    L.new(black.outputs[0], mix1.inputs[1])
    L.new(silver.outputs[0], mix1.inputs[2])
    mix2 = N.new("ShaderNodeMixShader")
    L.new(mt.outputs[0], mix2.inputs[0])
    L.new(mix1.outputs[0], mix2.inputs[1])
    L.new(teal.outputs[0], mix2.inputs[2])
    gap = principled(N, (0.002, 0.002, 0.002, 1), rough=0.8)
    mg = attr_mask(N, L, "d_gap", sharp=900.0)
    mix3 = N.new("ShaderNodeMixShader")
    L.new(mg.outputs[0], mix3.inputs[0])
    L.new(mix2.outputs[0], mix3.inputs[1])
    L.new(gap.outputs[0], mix3.inputs[2])
    L.new(mix3.outputs[0], out.inputs[0])
    return m


def carbon_material(name="carbon", gloss=True):
    """Exposed 2x2 twill carbon: weave pattern drives roughness + base."""
    m, N, L = new_mat(name)
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    b = principled(N, srgb("#0D0E10"), metal=0.0, rough=0.30, coat=1.0 if gloss else 0.0, coat_rough=0.06)
    tc = N.new("ShaderNodeTexCoord")
    mp = N.new("ShaderNodeMapping")
    mp.inputs["Scale"].default_value = (160, 160, 160)
    mp.inputs["Rotation"].default_value = (0, 0, math.radians(45))
    L.new(tc.outputs["Object"], mp.inputs["Vector"])
    ck = N.new("ShaderNodeTexChecker")
    ck.inputs["Scale"].default_value = 1.0
    ck.inputs["Color1"].default_value = srgb("#151719")
    ck.inputs["Color2"].default_value = srgb("#08090A")
    L.new(mp.outputs[0], ck.inputs["Vector"])
    L.new(ck.outputs["Color"], b.inputs["Base Color"])
    rmp = N.new("ShaderNodeMapRange")
    rmp.inputs["To Min"].default_value = 0.22
    rmp.inputs["To Max"].default_value = 0.42
    L.new(ck.outputs["Fac"], rmp.inputs["Value"])
    L.new(rmp.outputs[0], b.inputs["Roughness"])
    L.new(b.outputs[0], out.inputs[0])
    return m


def tyre_material(compound):
    m, N, L = new_mat("tyre")
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    rub = principled(N, srgb("#141414"), rough=0.78, spec=0.3)
    # micro texture / graining on the tread
    tc = N.new("ShaderNodeTexCoord")
    nz = N.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 260.0
    nz.inputs["Detail"].default_value = 6.0
    L.new(tc.outputs["Object"], nz.inputs["Vector"])
    bump = N.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.12
    L.new(nz.outputs["Fac"], bump.inputs["Height"])
    L.new(bump.outputs[0], rub.inputs["Normal"])
    rr = N.new("ShaderNodeMapRange")
    rr.inputs["To Min"].default_value = 0.62
    rr.inputs["To Max"].default_value = 0.88
    L.new(nz.outputs["Fac"], rr.inputs["Value"])
    L.new(rr.outputs[0], rub.inputs["Roughness"])
    # compound-coloured ring on sidewall (object space: radius in xz, |y| side)
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    vlen = N.new("ShaderNodeVectorMath")
    vlen.operation = "LENGTH"
    comb = N.new("ShaderNodeCombineXYZ")
    L.new(sep.outputs["X"], comb.inputs["X"])
    L.new(sep.outputs["Z"], comb.inputs["Z"])
    L.new(comb.outputs[0], vlen.inputs[0])
    m1 = N.new("ShaderNodeMapRange")  # ring between radius .268 and .278
    m1.interpolation_type = "LINEAR"
    m1.inputs["From Min"].default_value = 0.0
    m1.inputs["From Max"].default_value = 1.0
    ring_c = N.new("ShaderNodeMath")
    ring_c.operation = "SUBTRACT"
    ring_c.inputs[1].default_value = 0.275
    L.new(vlen.outputs["Value"], ring_c.inputs[0])
    ring_a = N.new("ShaderNodeMath")
    ring_a.operation = "ABSOLUTE"
    L.new(ring_c.outputs[0], ring_a.inputs[0])
    ring = N.new("ShaderNodeMath")
    ring.operation = "LESS_THAN"
    ring.inputs[1].default_value = 0.0055
    L.new(ring_a.outputs[0], ring.inputs[0])
    absy = N.new("ShaderNodeMath")
    absy.operation = "ABSOLUTE"
    L.new(sep.outputs["Y"], absy.inputs[0])
    side = N.new("ShaderNodeMath")
    side.operation = "GREATER_THAN"
    side.inputs[1].default_value = 0.09
    L.new(absy.outputs[0], side.inputs[0])
    both = N.new("ShaderNodeMath")
    both.operation = "MULTIPLY"
    L.new(ring.outputs[0], both.inputs[0])
    L.new(side.outputs[0], both.inputs[1])
    col = principled(N, compound, rough=0.55, spec=0.4)
    mix = N.new("ShaderNodeMixShader")
    L.new(both.outputs[0], mix.inputs[0])
    L.new(rub.outputs[0], mix.inputs[1])
    L.new(col.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    return m


def helmet_material():
    """Antonelli-style lid: sky-blue crown, Italian tricolore band, black chin,
    dark visor.  Object-space (unit sphere) masks."""
    m, N, L = new_mat("helmet")
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Object"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB")
    cr = ramp.color_ramp
    cr.interpolation = "CONSTANT"
    stops = [(0.0, "#0B0B0D"), (0.40, "#0B0B0D"), (0.47, "#009246"), (0.54, "#F4F5F0"),
             (0.61, "#CE2B37"), (0.68, "#5FB4E5"), (0.86, "#7CC7F0")]
    cr.elements[0].position = stops[0][0]
    cr.elements[0].color = srgb(stops[0][1])
    cr.elements[1].position = stops[1][0]
    cr.elements[1].color = srgb(stops[1][1])
    for p, c in stops[2:]:
        e = cr.elements.new(p)
        e.color = srgb(c)
    # z in [-1,1] -> [0,1]
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = -1.0
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    L.new(mr.outputs[0], ramp.inputs["Fac"])
    paint = principled(N, (1, 1, 1, 1), rough=0.18, coat=1.0, coat_rough=0.02)
    L.new(ramp.outputs[0], paint.inputs["Base Color"])
    visor = principled(N, srgb("#050607"), metal=0.6, rough=0.04, coat=1.0, coat_rough=0.0)
    # visor mask: x > 0.45 and -0.05 < z < 0.38
    gx = N.new("ShaderNodeMath"); gx.operation = "GREATER_THAN"; gx.inputs[1].default_value = 0.45
    L.new(sep.outputs["X"], gx.inputs[0])
    gz = N.new("ShaderNodeMath"); gz.operation = "GREATER_THAN"; gz.inputs[1].default_value = -0.05
    L.new(sep.outputs["Z"], gz.inputs[0])
    lz = N.new("ShaderNodeMath"); lz.operation = "LESS_THAN"; lz.inputs[1].default_value = 0.40
    L.new(sep.outputs["Z"], lz.inputs[0])
    a1 = N.new("ShaderNodeMath"); a1.operation = "MULTIPLY"
    L.new(gx.outputs[0], a1.inputs[0]); L.new(gz.outputs[0], a1.inputs[1])
    a2 = N.new("ShaderNodeMath"); a2.operation = "MULTIPLY"
    L.new(a1.outputs[0], a2.inputs[0]); L.new(lz.outputs[0], a2.inputs[1])
    mix = N.new("ShaderNodeMixShader")
    L.new(a2.outputs[0], mix.inputs[0])
    L.new(paint.outputs[0], mix.inputs[1])
    L.new(visor.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    return m


def halo_material():
    """Halo: silver on the upper surfaces, black underneath (normal-based)."""
    m, N, L = new_mat("halo")
    out = N["Material Output"]
    N.remove(N["Principled BSDF"])
    silver, black, teal = paint_layers(N, L)
    geo = N.new("ShaderNodeNewGeometry")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(geo.outputs["Normal"], sep.inputs[0])
    mr = N.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = 0.30
    mr.inputs["From Max"].default_value = 0.40
    L.new(sep.outputs["Z"], mr.inputs["Value"])
    mix = N.new("ShaderNodeMixShader")
    L.new(mr.outputs[0], mix.inputs[0])
    L.new(black.outputs[0], mix.inputs[1])
    L.new(silver.outputs[0], mix.inputs[2])
    L.new(mix.outputs[0], out.inputs[0])
    return m


class Mats:
    def __init__(self):
        self.body = body_material()
        self.carbon = carbon_material()
        self.carbon_matte = carbon_material("carbon_matte", gloss=False)
        self.black = simple_mat("gloss_black", srgb("#0A0B0C"), rough=0.35, coat=0.85, coat_rough=0.1)
        self.silver = simple_mat("silver", srgb("#B9BCC0"), metal=1.0, rough=0.24, coat=1.0, coat_rough=0.02)
        self.teal = simple_mat("teal", srgb("#00A19C"), metal=0.25, rough=0.28, coat=1.0)
        self.white = simple_mat("decal_white", srgb("#F2F3F4"), rough=0.3, coat=0.8)
        self.decal_black = simple_mat("decal_black", srgb("#060606"), rough=0.35, coat=0.8)
        self.rim = simple_mat("rim_mg", srgb("#1C1D1F"), metal=0.85, rough=0.32)
        self.rim_lip = simple_mat("rim_lip", srgb("#9DA1A6"), metal=1.0, rough=0.2)
        self.cover = simple_mat("wheel_cover", srgb("#0B0C0D"), rough=0.25, coat=1.0, coat_rough=0.04)
        self.tyre = tyre_material(srgb("#E10600"))  # soft compound band
        self.pirelli = simple_mat("pirelli_text", srgb("#E10600"), rough=0.5)
        self.pirelli_w = simple_mat("pirelli_white", srgb("#EDEDED"), rough=0.5)
        self.helmet = helmet_material()
        self.halo = halo_material()
        self.mirror = simple_mat("mirror", (0.9, 0.9, 0.92, 1), metal=1.0, rough=0.0)
        self.red_light = simple_mat("rain_light", srgb("#300000"), rough=0.2,
                                    emit=(1.0, 0.02, 0.01, 1), estr=25.0)
        self.tcam = simple_mat("tcam", srgb("#F4E500"), rough=0.3, coat=1.0)
        self.titanium = simple_mat("titanium", srgb("#6E6A66"), metal=1.0, rough=0.35)
        self.pad = simple_mat("padding", srgb("#121316"), rough=0.85)
        self.radiator = simple_mat("radiator", srgb("#1A1A1A"), metal=0.8, rough=0.5)


# =========================================================== car parts
def build_body(M):
    t = time.time()
    V, F, Nn = build_body_sdf(0.004)
    n = len(V) // 2
    # weld the mirror seam (y == 0)
    seam = np.where(np.abs(V[:n, 1]) < 1e-7)[0]
    remap = np.arange(len(V))
    remap[seam + n] = seam
    F = remap[F]
    # consistent outward winding
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    fn = np.cross(b - a, c - a)
    gn = Nn[F[:, 0]]
    if np.mean(np.sum(fn * gn, axis=1) > 0) < 0.5:
        F = F[:, ::-1]
    me = bpy.data.meshes.new("W17_body")
    me.vertices.add(len(V))
    me.vertices.foreach_set("co", V.astype(np.float32).ravel())
    me.loops.add(F.size)
    me.loops.foreach_set("vertex_index", F.astype(np.int32).ravel())
    me.polygons.add(len(F))
    me.polygons.foreach_set("loop_start", np.arange(0, F.size, 3, dtype=np.int32))
    me.update()
    me.validate()
    me.shade_smooth()
    ds, dt, dg = livery_fields(V)
    for nm, arr in (("d_silver", ds), ("d_teal", dt), ("d_gap", dg)):
        at = me.attributes.new(nm, "FLOAT", "POINT")
        at.data.foreach_set("value", arr)
    me.materials.append(M.body)
    ob = link(bpy.data.objects.new("W17_body", me))
    print(f"body: {len(V)} verts {len(F)} tris  {time.time() - t:.1f}s")
    return ob


def build_floor(M):
    half = [(-0.46, 0.0), (-0.48, 0.20), (-0.60, 0.42), (-0.78, 0.62), (-0.98, 0.74), (-1.22, 0.785),
            (-2.45, 0.785), (-2.70, 0.745), (-2.88, 0.665), (-2.98, 0.585), (-3.02, 0.535), (-3.02, 0.0)]
    full = half + [(x, -y) for x, y in reversed(half[1:-1])]
    extrude_poly("floor", full, "z", 0.040, 0.020, M.carbon, bevel=0.004)
    # floor edge lip + edge wing
    for s in (1, -1):
        extrude_poly(f"floor_edge_{s}", [(-1.25, 0.05), (-2.45, 0.05), (-2.55, 0.09), (-1.40, 0.10)],
                     "y", s * 0.781, 0.006, M.carbon)
        e = box(f"edge_wing_{s}", (-1.95, s * 0.765, 0.105), (0.80, 0.05, 0.005), M.carbon, 0.002,
                rot=(s * math.radians(-12), 0, 0))
    # 2026 in-wash bargeboards ahead of the sidepods
    for i, (x0, y0, h) in enumerate([(-0.66, 0.50, 0.26), (-0.80, 0.60, 0.22), (-0.94, 0.69, 0.17)]):
        for s in (1, -1):
            pts = [(x0 + 0.16, 0.05), (x0 - 0.16, 0.05), (x0 - 0.13, 0.05 + h * 0.8), (x0 + 0.05, 0.05 + h),
                   (x0 + 0.17, 0.05 + h * 0.75)]
            ob = extrude_poly(f"bargeboard_{i}_{s}", pts, "y", 0.0, 0.006, M.carbon, bevel=0.0015)
            ob.location = (0, s * y0, 0)
            ob.rotation_euler = (0, 0, s * math.radians(9))
    # diffuser: kick-up roof, side walls and two strakes
    xs = np.linspace(-2.95, -3.60, 14)
    zr = 0.050 + 0.215 * ((xs - xs[0]) / (xs[-1] - xs[0])) ** 1.6
    V, F = [], []
    for x, z in zip(xs, zr):
        for y in (-0.52, 0.52):
            V.append((x, y, z))
    for i in range(len(xs) - 1):
        F.append([2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2])
    roof = mesh_obj("diffuser_roof", V, F, M.carbon, smooth=True)
    so = roof.modifiers.new("sol", "SOLIDIFY")
    so.thickness = 0.008
    prof = [(x, z) for x, z in zip(xs, zr)] + [(-3.60, 0.03), (-2.95, 0.03)]
    for y in (0.52, -0.52, 0.20, -0.20):
        extrude_poly(f"diff_wall_{y}", prof, "y", y, 0.006 if abs(y) > 0.3 else 0.004, M.carbon, bevel=0.0015)
    # radiator cores visible in the inlets
    for s in (1, -1):
        box(f"radiator_{s}", (-1.27, s * 0.44, 0.53), (0.01, 0.27, 0.12), M.radiator, 0)


def build_front_wing(M):
    span = 0.905
    ys = np.linspace(0.0, span - 0.004, 22)
    main, f1, f2 = [], [], []
    for y in ys:
        s = y / span
        def sstep(a, b, v):
            t = min(1.0, max(0.0, (v - a) / (b - a)))
            return t * t * (3 - 2 * t)
        # raised 500 mm neutral centre section, drooping outboard, kicking up into the endplate
        z = 0.058 + 0.040 * (1 - sstep(0.20, 0.46, y)) + 0.020 * sstep(0.70, 0.90, y)
        st = (y, 1.035 - 0.03 * s, z, 0.285 - 0.03 * s, 3.0 + 6.0 * s)
        main.append(st)
        tx, tz = wing_te(st)
        st1 = (y, tx + 0.030, tz + 0.012 + 0.012 * s, 0.170, 18.0 + 8.0 * s)
        f1.append(st1)
        tx, tz = wing_te(st1)
        st2 = (y, tx + 0.022, tz + 0.010 + 0.010 * s, 0.135, 30.0 + 9.0 * s)
        f2.append(st2)
    for nm, st, mat, th in (("fw_main", main, M.black, 0.09), ("fw_flap1", f1, M.black, 0.10),
                            ("fw_flap2", f2, M.silver, 0.10)):
        full = [(-y, *r) for (y, *r) in reversed(st[1:])] + st
        wing(nm, full, mat, t=th, m=0.05)
    # teal trailing-edge pin line on the top flap
    tl = [(y, *wing_te(s)) for (y, *_), s in zip(f2, f2)]
    for side in (1, -1):
        pts = [(x - 0.002, side * y, z + 0.002) for y, x, z in tl[2:]]
        tube(f"fw_teal_{side}", pts, 0.0035, M.teal, res=2)
    # endplates
    ep = [(1.07, 0.030), (1.07, 0.160), (1.01, 0.250), (0.86, 0.300), (0.60, 0.300),
          (0.52, 0.240), (0.52, 0.030)]
    for s in (1, -1):
        extrude_poly(f"fw_endplate_{s}", ep, "y", s * (span + 0.004), 0.008, M.black)
        extrude_poly(f"fw_footplate_{s}", [(1.07, 0.035), (0.52, 0.035), (0.52, 0.045), (1.07, 0.045)],
                     "y", s * (span - 0.04), 0.08, M.black)
        t = text_mesh(f"fw_ms_{s}", "Microsoft", 0.050, M.white, font=FONT_BOLD)
        if s > 0:
            place(t, (0.80, span + 0.0095, 0.17), (-1, 0, 0), (0, 0, 1))
        else:
            place(t, (0.80, -span - 0.0095, 0.17), (1, 0, 0), (0, 0, 1))
        # silver/teal flash on the endplate top
        extrude_poly(f"fw_ep_teal_{s}", [(1.01, 0.235), (0.86, 0.285), (0.60, 0.285), (0.60, 0.270),
                                         (0.86, 0.270), (1.01, 0.222)], "y", s * (span + 0.0085), 0.002,
                     M.teal, bevel=0)


def build_rear_wing(M):
    span = 0.495
    ys = np.linspace(0.0, span, 12)
    main, f1, f2 = [], [], []
    for y in ys:
        st = (y, -3.640, 0.765 - 0.008 * (1 - (y / span) ** 2), 0.250, 7.0)
        main.append(st)
        tx, tz = wing_te(st)
        st1 = (y, tx + 0.025, tz + 0.012, 0.165, 24.0)
        f1.append(st1)
        tx, tz = wing_te(st1)
        f2.append((y, tx + 0.020, tz + 0.010, 0.120, 38.0))
    for nm, st, mat in (("rw_main", main, M.black), ("rw_flap1", f1, M.black), ("rw_flap2", f2, M.silver)):
        full = [(-y, *r) for (y, *r) in reversed(st[1:])] + st
        wing(nm, full, mat, t=0.11, m=0.06)
    ep = [(-3.585, 0.470), (-3.570, 0.870), (-3.640, 0.952), (-4.150, 0.952), (-4.185, 0.900),
          (-4.160, 0.470), (-3.960, 0.410), (-3.760, 0.410)]
    for s in (1, -1):
        extrude_poly(f"rw_endplate_{s}", ep, "y", s * (span + 0.006), 0.010, M.black)
        t = text_mesh(f"rw_pet_{s}", "PETRONAS", 0.085, M.white, spacing=1.05)
        if s > 0:
            place(t, (-3.88, span + 0.0125, 0.62), (-1, 0, 0), (0, 0, 1))
        else:
            place(t, (-3.88, -span - 0.0125, 0.62), (1, 0, 0), (0, 0, 1))
        # teal flash
        extrude_poly(f"rw_ep_teal_{s}", [(-3.575, 0.80), (-4.170, 0.86), (-4.172, 0.88), (-3.574, 0.82)],
                     "y", s * (span + 0.0115), 0.002, M.teal, bevel=0)
        # LED rain lights on endplate trailing edge (2024+ regs)
        box(f"rw_led_{s}", (-4.176, s * (span + 0.006), 0.66), (0.010, 0.012, 0.20), M.red_light, 0.002,
            rot=(0, math.radians(-4), 0))
        # swan-neck pylons
        extrude_poly(f"rw_pylon_{s}", [(-3.70, 0.36), (-3.88, 0.36), (-3.84, 0.60), (-3.76, 0.78),
                                       (-3.68, 0.79), (-3.72, 0.60)], "y", s * 0.045, 0.012, M.black)
    # central rain light on crash structure
    box("rain_light", (-4.012, 0, 0.31), (0.012, 0.075, 0.045), M.red_light, 0.004)


def build_halo(M):
    left = [(-1.615, 0.215, 0.625), (-1.53, 0.226, 0.735), (-1.36, 0.218, 0.825),
            (-1.15, 0.178, 0.866), (-1.00, 0.098, 0.880), (-0.945, 0.0, 0.884)]
    pts = left + [(x, -y, z) for x, y, z in reversed(left[:-1])]
    P = catmull(pts, 10)
    tube("halo_ring", P, 0.022, M.halo, res=6)
    pil = catmull([(-0.948, 0, 0.880), (-0.915, 0, 0.82), (-0.86, 0, 0.73), (-0.80, 0, 0.64)], 8)
    tube("halo_pillar", pil, 0.020, M.halo, res=6)
    # cockpit furniture: headrest padding, steering wheel hint
    for s in (1, -1):
        box(f"headrest_{s}", (-1.40, s * 0.168, 0.615), (0.34, 0.06, 0.12), M.pad, 0.02)
    box("headrest_back", (-1.555, 0, 0.62), (0.07, 0.30, 0.14), M.pad, 0.02)


def build_driver(M):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=1.0)
    h = bpy.context.active_object
    h.name = "helmet"
    h.location = (-1.37, 0, 0.738)
    h.scale = (0.145, 0.118, 0.128)
    h.data.shade_smooth()
    h.data.materials.append(M.helmet)
    return h


def build_mirrors(M):
    for s in (1, -1):
        hsg = box(f"mirror_housing_{s}", (-0.975, s * 0.475, 0.735), (0.075, 0.180, 0.072), M.silver, 0.0,
                  rot=(0, math.radians(-6), 0))
        bv = add_mod_bevel(hsg, 0.024, 5)
        bv.limit_method = "NONE"
        bpy.ops.mesh.primitive_circle_add(vertices=32, radius=1.0, fill_type="NGON")
        g = bpy.context.active_object
        g.name = f"mirror_glass_{s}"
        g.location = (-1.0145, s * 0.475, 0.731)
        g.rotation_euler = (0, math.radians(-90), 0)
        g.scale = (0.030, 0.080, 1)
        g.data.materials.append(M.mirror)
        strut(f"mirror_stalk_{s}", (-0.99, s * 0.455, 0.705), (-1.07, s * 0.45, 0.615), 0.05, 0.010, M.black)


def build_suspension(M):
    for s in (1, -1):
        def P(x, y, z):
            return (x, s * y, z)
        # ----- front (pushrod)
        strut(f"f_uwb_f_{s}", P(0.24, 0.10, 0.455), P(0.0, 0.695, 0.505), 0.055, 0.016, M.carbon)
        strut(f"f_uwb_r_{s}", P(-0.33, 0.165, 0.540), P(0.0, 0.695, 0.505), 0.055, 0.016, M.carbon)
        strut(f"f_lwb_f_{s}", P(0.28, 0.085, 0.245), P(0.01, 0.715, 0.170), 0.060, 0.016, M.carbon)
        strut(f"f_lwb_r_{s}", P(-0.32, 0.160, 0.215), P(0.01, 0.715, 0.170), 0.060, 0.016, M.carbon)
        strut(f"f_push_{s}", P(-0.03, 0.680, 0.190), P(-0.14, 0.140, 0.585), 0.045, 0.016, M.carbon)
        strut(f"f_track_{s}", P(0.10, 0.70, 0.245), P(0.17, 0.095, 0.290), 0.040, 0.014, M.carbon)
        # ----- rear (pushrod)
        strut(f"r_uwb_f_{s}", P(-3.02, 0.13, 0.430), P(-3.38, 0.615, 0.500), 0.050, 0.015, M.carbon)
        strut(f"r_uwb_r_{s}", P(-3.58, 0.07, 0.400), P(-3.38, 0.615, 0.500), 0.050, 0.015, M.carbon)
        strut(f"r_lwb_f_{s}", P(-2.98, 0.12, 0.150), P(-3.40, 0.640, 0.160), 0.055, 0.015, M.carbon)
        strut(f"r_lwb_r_{s}", P(-3.58, 0.065, 0.180), P(-3.40, 0.640, 0.160), 0.055, 0.015, M.carbon)
        strut(f"r_push_{s}", P(-3.42, 0.610, 0.180), P(-3.24, 0.110, 0.400), 0.040, 0.015, M.carbon)
        strut(f"r_toe_{s}", P(-3.62, 0.620, 0.300), P(-3.62, 0.060, 0.300), 0.035, 0.013, M.carbon)
        strut(f"r_drive_{s}", P(-3.40, 0.060, 0.330), P(-3.40, 0.600, R_R), 0.050, 0.050, M.titanium)
        # brake ducts (drums) + 2026 wheel-wake bodywork
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.165, depth=0.07,
                                            location=(0, s * (F_Y - F_W / 2 - 0.05), F_R),
                                            rotation=(math.radians(90), 0, 0))
        d = bpy.context.active_object
        d.name = f"f_brakeduct_{s}"
        d.data.materials.append(M.carbon)
        d.data.shade_smooth()
        extrude_poly(f"f_wheelfin_{s}", [(0.23, 0.10), (0.05, 0.08), (-0.18, 0.12), (-0.20, 0.19),
                                         (0.02, 0.15), (0.21, 0.17)], "y", s * (F_Y - F_W / 2 - 0.09),
                     0.006, M.carbon)
        bpy.ops.mesh.primitive_cylinder_add(vertices=48, radius=0.16, depth=0.08,
                                            location=(-WB, s * (R_Y - R_W / 2 - 0.05), R_R),
                                            rotation=(math.radians(90), 0, 0))
        d = bpy.context.active_object
        d.name = f"r_brakeduct_{s}"
        d.data.materials.append(M.carbon)
        d.data.shade_smooth()


def superellipse_profile(r_in, r_out, w, n=4.0, k=96):
    rc, a, b = (r_in + r_out) / 2, (r_out - r_in) / 2, w / 2
    t = np.linspace(0, 2 * np.pi, k, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    r = rc + a * np.sign(c) * np.abs(c) ** (2 / n)
    y = b * np.sign(s) * np.abs(s) ** (2 / n)
    # sidewall bulge
    y = y * (1 + 0.035 * np.cos(np.pi * (r - rc) / (2 * a)) ** 2)
    return np.column_stack([r, y])


def build_wheel(M, name, cx, cy, R, W, side):
    objs = []
    prof = superellipse_profile(RIM_R + 0.004, R, W, n=4.6)
    tyre = lathe(f"{name}_tyre", prof, M.tyre, seg=160)
    tyre.location = (cx, cy, R)
    objs.append(tyre)
    # rim barrel + lip
    rp = [(0.195, -W * 0.46), (RIM_R + 0.006, -W * 0.46), (RIM_R + 0.006, W * 0.44),
          (RIM_R + 0.016, W * 0.47), (RIM_R + 0.012, W * 0.49), (0.21, W * 0.48), (0.195, W * 0.45)]
    if side < 0:
        rp = [(r, -w) for r, w in rp][::-1]
    rim = lathe(f"{name}_rim", rp, M.rim, seg=96)
    rim.location = (cx, cy, R)
    lip = lathe(f"{name}_lip", [(RIM_R + 0.0125, side * W * 0.47), (RIM_R + 0.0175, side * W * 0.475),
                 (RIM_R + 0.0175, side * W * 0.485), (RIM_R + 0.0125, side * W * 0.49)], M.rim_lip, seg=96)
    lip.location = (cx, cy, R)
    # aero wheel cover (mandatory since 2022), slightly concave, with hub
    cov = [(0.0, side * (W * 0.43)), (0.15, side * (W * 0.445)), (RIM_R + 0.004, side * (W * 0.47)),
           (RIM_R + 0.004, side * (W * 0.45)), (0.0, side * (W * 0.41))]
    cv = lathe(f"{name}_cover", cov if side > 0 else cov[::-1], M.cover, seg=96)
    cv.location = (cx, cy, R)
    bpy.ops.mesh.primitive_cylinder_add(vertices=6, radius=0.045, depth=0.03,
                                        location=(cx, cy + side * W * 0.45, R),
                                        rotation=(math.radians(90), 0, 0))
    nut = bpy.context.active_object
    nut.name = f"{name}_nut"
    nut.data.materials.append(M.titanium)
    add_mod_bevel(nut, 0.004, 2)
    # sidewall lettering (outer face)
    wy = W / 2 * (1 + 0.035) + 0.0015
    for i, (txt, mat, ang) in enumerate((("PIRELLI", M.pirelli_w, 90), ("P ZERO", M.pirelli, 270),
                                          ("PIRELLI", M.pirelli_w, 210), ("P ZERO", M.pirelli, 30))):
        bpy.ops.curve.primitive_bezier_circle_add(radius=0.305 - (0.0 if "PIR" in txt else 0.0))
        circ = bpy.context.active_object
        circ.name = f"{name}_txtpath_{i}"
        cu = bpy.data.curves.new(f"{name}_txt_{i}", "FONT")
        cu.body = txt
        cu.size = 0.034 if "PIR" in txt else 0.028
        cu.align_x = "CENTER"
        cu.align_y = "CENTER"
        cu.extrude = 0.0006
        cu.follow_curve = circ
        try:
            if FONT_BOLD:
                cu.font = bpy.data.fonts.load(FONT_BOLD, check_existing=True)
        except Exception:
            pass
        to = link(bpy.data.objects.new(f"{name}_txt_{i}", cu))
        cu.materials.append(mat)
        # text on curve starts at angle 0 going CCW in local XY; rotate to place
        to.rotation_euler = (0, 0, 0)
        root = bpy.data.objects.new(f"{name}_txtroot_{i}", None)
        link(root)
        circ.parent = root
        to.parent = root
        circ.rotation_euler = (0, 0, math.radians(ang))
        to.rotation_euler = (0, 0, math.radians(ang))
        # local XY plane -> wheel side plane (x,z), normal = +/- y
        if side > 0:
            root.matrix_world = Matrix(((1, 0, 0, cx), (0, 0, -1, cy + wy), (0, 1, 0, R), (0, 0, 0, 1)))
        else:
            root.matrix_world = Matrix(((-1, 0, 0, cx), (0, 0, 1, cy - wy), (0, 1, 0, R), (0, 0, 0, 1)))
        circ.hide_render = True
        circ.hide_viewport = True
    return objs


def build_wheels(M):
    for s in (1, -1):
        build_wheel(M, f"FW{s}", 0.0, s * F_Y, F_R, F_W, s)
        build_wheel(M, f"RW{s}", -WB, s * R_Y, R_R, R_W, s)


def build_details(M, body):
    # T-camera on the airbox (yellow = team's second car designation)
    box("tcam", (-1.735, 0, 0.985), (0.10, 0.055, 0.03), M.tcam, 0.008)
    box("tcam_pylon", (-1.735, 0, 0.955), (0.05, 0.012, 0.04), M.black, 0.003)
    # pitot / antenna
    tube("antenna", [(-2.05, 0, 0.93), (-2.08, 0, 1.02)], 0.003, M.black, res=2)
    # car number 12 on the nose (white on the black nose band) and engine cover
    n1 = text_mesh("nose_12", "12", 0.085, M.decal_black, font=FONT_ITAL)
    place(n1, (0.36, 0, 0.318), (0, 1, 0), (-1, 0, 0.18))
    shrink_to(n1, body, 0.0015)
    for s in (1, -1):
        n2 = text_mesh(f"ec_12_{s}", "12", 0.07, M.white, font=FONT_ITAL)
        if s > 0:
            place(n2, (-1.92, 0.118, 0.80), (-1, 0, 0), (0, 0, 1))
        else:
            place(n2, (-1.92, -0.118, 0.80), (1, 0, 0), (0, 0, 1))
        shrink_to(n2, body, 0.0015)
        # PETRONAS on engine-cover flank, teal on black
        t = text_mesh(f"ec_pet_{s}", "PETRONAS", 0.060, M.teal, spacing=1.05)
        if s > 0:
            place(t, (-2.62, 0.21, 0.47), (-1, 0, -0.22), (0, 0.15, 1))
        else:
            place(t, (-2.62, -0.21, 0.47), (1, 0, 0.22), (0, -0.15, 1))
        shrink_to(t, body, 0.0015)
        # Microsoft on the airbox flank
        ms = text_mesh(f"airbox_ms_{s}", "Microsoft", 0.045, M.white)
        if s > 0:
            place(ms, (-2.15, 0.112, 0.68), (-1, 0, -0.28), (0, 0, 1))
        else:
            place(ms, (-2.15, -0.112, 0.68), (1, 0, 0.28), (0, 0, 1))
        shrink_to(ms, body, 0.0015)
    # Mercedes three-pointed star on the nose and engine cover
    for loc, size, mat, xa, ya in (((0.06, 0, 0.405), 0.055, M.decal_black, (0, 1, 0), (-1, 0, 0.25)),):
        star = star_mesh("nose_star", size, mat)
        place(star, loc, xa, ya)
        shrink_to(star, body, 0.0015)


def star_mesh(name, R, mat):
    V, F = [], []
    # ring
    k = 64
    for i in range(k):
        a = 2 * np.pi * i / k
        V.append((R * np.cos(a), R * np.sin(a), 0))
        V.append((R * 0.86 * np.cos(a), R * 0.86 * np.sin(a), 0))
    for i in range(k):
        j = (i + 1) % k
        F.append([2 * i, 2 * j, 2 * j + 1, 2 * i + 1])
    base = len(V)
    V.append((0, 0, 0))
    for i in range(3):
        a = np.pi / 2 + i * 2 * np.pi / 3
        b1 = a + np.pi / 3
        V.append((R * 0.86 * np.cos(a), R * 0.86 * np.sin(a), 0))
        V.append((R * 0.16 * np.cos(b1), R * 0.16 * np.sin(b1), 0))
    for i in range(3):
        tip = base + 1 + 2 * i
        nb = base + 2 + 2 * i
        pb = base + 2 + 2 * ((i - 1) % 3)
        F.append([base, pb, tip])
        F.append([base, tip, nb])
    return mesh_obj(name, V, F, mat, smooth=False)


# =========================================================== environment
def studio(scene):
    w = bpy.data.worlds.new("studio")
    scene.world = w
    w.use_nodes = True
    N, L = w.node_tree.nodes, w.node_tree.links
    bg = N["Background"]
    tc = N.new("ShaderNodeTexCoord")
    sep = N.new("ShaderNodeSeparateXYZ")
    L.new(tc.outputs["Generated"], sep.inputs[0])
    ramp = N.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.45
    ramp.color_ramp.elements[0].color = (0.004, 0.0045, 0.005, 1)
    ramp.color_ramp.elements[1].position = 0.62
    ramp.color_ramp.elements[1].color = (0.020, 0.021, 0.024, 1)
    L.new(sep.outputs["Z"], ramp.inputs["Fac"])
    L.new(ramp.outputs[0], bg.inputs["Color"])
    bg.inputs["Strength"].default_value = 1.0

    # glossy showroom floor
    m, Nn, Ln = new_mat("studio_floor")
    out = Nn["Material Output"]
    Nn.remove(Nn["Principled BSDF"])
    b = principled(Nn, srgb("#0E0F10"), rough=0.30, spec=0.35)
    tcn = Nn.new("ShaderNodeTexCoord")
    nz = Nn.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.6
    nz.inputs["Detail"].default_value = 3.0
    Ln.new(tcn.outputs["Object"], nz.inputs["Vector"])
    mr = Nn.new("ShaderNodeMapRange")
    mr.inputs["To Min"].default_value = 0.24
    mr.inputs["To Max"].default_value = 0.42
    Ln.new(nz.outputs["Fac"], mr.inputs["Value"])
    Ln.new(mr.outputs[0], b.inputs["Roughness"])
    Ln.new(b.outputs[0], out.inputs[0])
    bpy.ops.mesh.primitive_plane_add(size=80, location=(-1.6, 0, 0))
    fl = bpy.context.active_object
    fl.name = "studio_floor"
    fl.data.materials.append(m)

    # softboxes: big overhead key, two long side strips, rear rim, front fill
    def area(name, loc, rot, size, power, shape="RECTANGLE", sy=None, temp=(1, 1, 1)):
        ld = bpy.data.lights.new(name, "AREA")
        ld.shape = shape
        ld.size = size
        ld.size_y = sy or size
        ld.energy = power
        ld.color = temp
        o = bpy.data.objects.new(name, ld)
        o.location = loc
        o.rotation_euler = rot
        link(o)
        return o

    area("key_top", (-1.6, 0, 3.8), (0, 0, 0), 5.5, 1100, sy=1.8)
    area("strip_L", (-1.6, 3.4, 2.1), (math.radians(-58), 0, 0), 7.0, 380, sy=0.30, temp=(0.96, 0.98, 1.0))
    area("strip_R", (-1.6, -3.4, 2.1), (math.radians(58), 0, 0), 7.0, 380, sy=0.30, temp=(0.96, 0.98, 1.0))
    area("rim_back", (-7.5, 0, 1.6), (0, math.radians(-75), 0), 3.0, 450, sy=1.0)
    area("fill_front", (5.0, 2.5, 1.4), (0, math.radians(70), math.radians(25)), 2.5, 120)


def track(scene):
    """Late-afternoon circuit: physical sky + sun, rubbered asphalt with painted
    track limits, kerbs, grass, barrier with advertising boards, grandstand."""
    w = bpy.data.worlds.new("sky")
    scene.world = w
    w.use_nodes = True
    N, L = w.node_tree.nodes, w.node_tree.links
    sky = N.new("ShaderNodeTexSky")
    try:
        sky.sky_type = "MULTIPLE_SCATTERING"
    except Exception:
        sky.sky_type = "HOSEK_WILKIE"
    for k, v in (("sun_elevation", math.radians(24)), ("sun_rotation", math.radians(-35)),
                 ("altitude", 2240.0), ("air_density", 1.0), ("aerosol_density", 1.6)):
        try:
            setattr(sky, k, v)
        except Exception:
            pass
    try:
        sky.sun_disc = False
    except Exception:
        pass
    L.new(sky.outputs[0], N["Background"].inputs["Color"])
    N["Background"].inputs["Strength"].default_value = 0.16
    sun = bpy.data.lights.new("sun", "SUN")
    sun.energy = 5.5
    sun.angle = math.radians(0.55)
    sun.color = (1.0, 0.92, 0.80)
    so = link(bpy.data.objects.new("sun", sun))
    sdir = -Vector((0.55, -0.85, 0.48)).normalized()
    so.rotation_euler = sdir.to_track_quat("-Z", "Y").to_euler()

    # ---- asphalt
    m, Nn, Ln = new_mat("asphalt")
    out = Nn["Material Output"]
    Nn.remove(Nn["Principled BSDF"])
    tc = Nn.new("ShaderNodeTexCoord")
    sep = Nn.new("ShaderNodeSeparateXYZ")
    Ln.new(tc.outputs["Object"], sep.inputs[0])
    vor = Nn.new("ShaderNodeTexVoronoi")
    vor.inputs["Scale"].default_value = 140
    Ln.new(tc.outputs["Object"], vor.inputs["Vector"])
    nz = Nn.new("ShaderNodeTexNoise")
    nz.inputs["Scale"].default_value = 0.35
    nz.inputs["Detail"].default_value = 6
    Ln.new(tc.outputs["Object"], nz.inputs["Vector"])
    agg = Nn.new("ShaderNodeValToRGB")
    agg.color_ramp.elements[0].color = srgb("#2A2B2D")
    agg.color_ramp.elements[1].color = srgb("#55575A")
    Ln.new(vor.outputs["Distance"], agg.inputs["Fac"])
    patch = Nn.new("ShaderNodeValToRGB")
    patch.color_ramp.elements[0].position = 0.35
    patch.color_ramp.elements[0].color = srgb("#1C1D1F")
    patch.color_ramp.elements[1].position = 0.65
    patch.color_ramp.elements[1].color = srgb("#3A3B3D")
    Ln.new(nz.outputs["Fac"], patch.inputs["Fac"])
    mixc = Nn.new("ShaderNodeMix")
    mixc.data_type = "RGBA"
    mixc.blend_type = "MIX"
    mixc.inputs["Factor"].default_value = 0.55
    Ln.new(patch.outputs[0], mixc.inputs["A"])
    Ln.new(agg.outputs[0], mixc.inputs["B"])
    # rubbered racing line around y ~ 0 (darker band)
    ay = Nn.new("ShaderNodeMath"); ay.operation = "ABSOLUTE"
    Ln.new(sep.outputs["Y"], ay.inputs[0])
    rl = Nn.new("ShaderNodeMapRange")
    rl.inputs["From Min"].default_value = 0.6
    rl.inputs["From Max"].default_value = 2.2
    rl.inputs["To Min"].default_value = 0.55
    rl.inputs["To Max"].default_value = 1.0
    Ln.new(ay.outputs[0], rl.inputs["Value"])
    dark = Nn.new("ShaderNodeMix")
    dark.data_type = "RGBA"
    dark.blend_type = "MULTIPLY"
    dark.inputs["Factor"].default_value = 1.0
    Ln.new(mixc.outputs["Result"], dark.inputs["A"])
    comb = Nn.new("ShaderNodeCombineColor")
    for i in range(3):
        Ln.new(rl.outputs[0], comb.inputs[i])
    Ln.new(comb.outputs[0], dark.inputs["B"])
    # white track-limit line at |y| = 5.6
    paint = Nn.new("ShaderNodeMath"); paint.operation = "COMPARE"
    paint.inputs[1].default_value = 5.6
    paint.inputs[2].default_value = 0.10
    Ln.new(ay.outputs[0], paint.inputs[0])
    mixw = Nn.new("ShaderNodeMix")
    mixw.data_type = "RGBA"
    Ln.new(paint.outputs[0], mixw.inputs["Factor"])
    Ln.new(dark.outputs["Result"], mixw.inputs["A"])
    mixw.inputs["B"].default_value = srgb("#D5D6D0")
    b = principled(Nn, (0.05, 0.05, 0.05, 1), rough=0.82, spec=0.45)
    Ln.new(mixw.outputs["Result"], b.inputs["Base Color"])
    bump = Nn.new("ShaderNodeBump")
    bump.inputs["Strength"].default_value = 0.45
    bump.inputs["Distance"].default_value = 0.003
    Ln.new(vor.outputs["Distance"], bump.inputs["Height"])
    Ln.new(bump.outputs[0], b.inputs["Normal"])
    Ln.new(b.outputs[0], out.inputs[0])
    V = [(-300, -8.2, 0), (300, -8.2, 0), (300, 8.2, 0), (-300, 8.2, 0)]
    mesh_obj("asphalt", V, [[0, 1, 2, 3]], m, smooth=False)

    # ---- grass run-off
    gm, Ng, Lg = new_mat("grass")
    outg = Ng["Material Output"]
    Ng.remove(Ng["Principled BSDF"])
    tcg = Ng.new("ShaderNodeTexCoord")
    ng = Ng.new("ShaderNodeTexNoise")
    ng.inputs["Scale"].default_value = 2.0
    ng.inputs["Detail"].default_value = 10
    Lg.new(tcg.outputs["Object"], ng.inputs["Vector"])
    gr = Ng.new("ShaderNodeValToRGB")
    gr.color_ramp.elements[0].color = srgb("#2F4A1E")
    gr.color_ramp.elements[1].color = srgb("#6B7F3A")
    Lg.new(ng.outputs["Fac"], gr.inputs["Fac"])
    bg = principled(Ng, (0.1, 0.2, 0.05, 1), rough=0.95, spec=0.2)
    Lg.new(gr.outputs[0], bg.inputs["Base Color"])
    Lg.new(bg.outputs[0], outg.inputs[0])
    for sgn in (1, -1):
        y0, y1 = sgn * 8.2, sgn * 60
        mesh_obj(f"grass_{sgn}", [(-300, y0, -0.01), (300, y0, -0.01), (300, y1, -0.01), (-300, y1, -0.01)],
                 [[0, 1, 2, 3]] if sgn > 0 else [[3, 2, 1, 0]], gm, smooth=False)

    # ---- kerbs (camera side) and painted sausage-free apex kerb
    km_r = simple_mat("kerb_red", srgb("#C8102E"), rough=0.55, coat=0.3)
    km_w = simple_mat("kerb_white", srgb("#E6E6E2"), rough=0.55, coat=0.3)
    for i in range(-40, 30):
        box(f"kerb_{i}", (i * 1.0 + 0.5, -6.6, 0.014), (0.99, 1.6, 0.028), km_r if i % 2 else km_w, 0.008)

    # ---- barrier with advertising boards + debris fence, far side
    ad_cols = ["#00A19C", "#0B0C0E", "#E6E6E6", "#1B3B8C", "#C8102E", "#0B0C0E"]
    ads = [simple_mat(f"ad_{i}", srgb(c), rough=0.45, coat=0.2) for i, c in enumerate(ad_cols)]
    for i in range(-30, 30):
        box(f"ad_{i}", (i * 6.0, 15.0, 0.55), (5.95, 0.25, 1.1), ads[i % len(ads)], 0.01)
    conc = simple_mat("concrete", srgb("#8E8C86"), rough=0.9)
    box("barrier_base", (0, 15.2, 0.05), (360, 0.6, 0.1), conc, 0.0)
    pole = simple_mat("pole", srgb("#5A5D60"), metal=0.8, rough=0.4)
    for i in range(-60, 60):
        box(f"fence_pole_{i}", (i * 3.0, 15.3, 2.3), (0.06, 0.06, 3.5), pole, 0.0)
    fence = simple_mat("fence", srgb("#3B3E42"), metal=0.6, rough=0.5)
    box("fence_rail", (0, 15.3, 4.0), (360, 0.04, 0.05), fence, 0.0)
    # grandstand + crowd colour noise
    cm, Nc, Lc = new_mat("crowd")
    outc = Nc["Material Output"]
    Nc.remove(Nc["Principled BSDF"])
    tcc = Nc.new("ShaderNodeTexCoord")
    vc = Nc.new("ShaderNodeTexVoronoi")
    vc.inputs["Scale"].default_value = 3.5
    Lc.new(tcc.outputs["Object"], vc.inputs["Vector"])
    bc = principled(Nc, (0.2, 0.2, 0.2, 1), rough=0.9)
    hsv = Nc.new("ShaderNodeHueSaturation")
    hsv.inputs["Saturation"].default_value = 0.9
    hsv.inputs["Value"].default_value = 0.30
    Lc.new(vc.outputs["Color"], hsv.inputs["Color"])
    Lc.new(hsv.outputs[0], bc.inputs["Base Color"])
    Lc.new(bc.outputs[0], outc.inputs[0])
    extrude_poly("grandstand", [(26, 0.0), (26, 1.8), (44, 11.0), (44, 0.0)], "x", 0.0, 300.0, cm, bevel=0)
    roof = simple_mat("roof", srgb("#D9DBDD"), metal=0.3, rough=0.5)
    box("stand_roof", (0, 40, 15.5), (300, 14, 0.4), roof, 0.0, rot=(math.radians(-5), 0, 0))
    for i in range(-15, 16):
        box(f"stand_col_{i}", (i * 10.0, 45.0, 7.8), (0.4, 0.4, 15.6), pole, 0.0)


def make_car_rig(scene, speed, fps):
    """Parent the whole car to an empty, wheels to spinning hubs, and key a
    constant-velocity pass so Cycles motion blur streaks the world and spins
    the wheels.  The camera rides with the car (classic tracking shot)."""
    env_prefix = ("asphalt", "grass", "kerb", "ad_", "barrier", "fence", "grandstand", "stand_", "sun",
                  "cam_")
    car = bpy.data.objects.new("CAR", None)
    link(car)
    hubs = {}
    for nm, cx, cy, R in (("FW1", 0.0, F_Y, F_R), ("FW-1", 0.0, -F_Y, F_R),
                          ("RW1", -WB, R_Y, R_R), ("RW-1", -WB, -R_Y, R_R)):
        h = bpy.data.objects.new(f"hub_{nm}", None)
        h.location = (cx, cy, R)
        link(h)
        h.parent = car
        hubs[nm] = (h, R)
    bpy.context.view_layer.update()
    for ob in list(scene.objects):
        if ob.parent is not None or ob is car or ob.name.startswith("hub_") or ob.name.startswith(env_prefix):
            continue
        if ob.type == "LIGHT":
            continue
        target = car
        for nm in hubs:
            if ob.name.startswith(nm + "_"):
                target = hubs[nm][0]
        mw = ob.matrix_world.copy()
        ob.parent = target
        ob.matrix_parent_inverse = target.matrix_world.inverted()
        ob.matrix_world = mw
    dt = 1.0 / fps
    for f in (0, 1, 2):
        car.location = ((f - 1) * speed * dt, 0, 0)
        car.keyframe_insert("location", frame=f)
        for h, R in hubs.values():
            h.rotation_euler = (0, (f - 1) * speed * dt / R, 0)
            h.keyframe_insert("rotation_euler", frame=f)
    scene.frame_set(1)
    return car



# =========================================================== render
VIEWS = {
    # name: (camera location, target, lens mm, f-stop or None)
    "hero":   ((3.05, 4.75, 1.10), (-1.62, 0.0, 0.36), 42, 5.6),
    "side":   ((-1.62, 11.5, 0.62), (-1.62, 0.0, 0.40), 70, None),
    "rear":   ((-7.6, -3.9, 1.35), (-2.0, 0.0, 0.38), 45, 5.6),
    "top":    ((-1.62, 0.0, 14.0), (-1.62, 0.0, 0.0), 80, None),
    "front":  ((5.6, -0.9, 0.58), (-0.6, 0.0, 0.40), 50, 5.6),
    "detail": ((0.35, 2.05, 1.32), (-1.25, 0.25, 0.60), 50, 2.8),
    "track":  ((2.9, -4.3, 0.62), (-1.45, 0.0, 0.40), 40, None),
}


def enable_gpu():
    """Use the GPU when Cycles finds one (Apple Metal on M-series Macs, NVIDIA OptiX/CUDA,
    AMD HIP, Intel oneAPI); otherwise stay on the CPU."""
    try:
        prefs = bpy.context.preferences.addons["cycles"].preferences
    except Exception:
        return None
    for kind in ("METAL", "OPTIX", "CUDA", "HIP", "ONEAPI"):
        try:
            prefs.compute_device_type = kind
            prefs.get_devices()
        except Exception:
            continue
        gpus = [d for d in prefs.devices if d.type == kind]
        if gpus:
            for d in prefs.devices:
                d.use = d.type == kind
            return kind
    return None


def setup_render(scene, res, samples):
    scene.render.engine = "CYCLES"
    c = scene.cycles
    gpu = enable_gpu()
    c.device = "GPU" if gpu else "CPU"
    print(f"Cycles device: {gpu + ' GPU' if gpu else 'CPU'}", flush=True)
    c.samples = samples
    c.use_adaptive_sampling = True
    c.adaptive_threshold = 0.015
    c.use_denoising = True
    try:
        c.denoiser = "OPENIMAGEDENOISE"
    except Exception:
        pass
    c.max_bounces = 10
    c.glossy_bounces = 6
    c.diffuse_bounces = 4
    c.transmission_bounces = 4
    c.sample_clamp_indirect = 8.0
    c.caustics_reflective = False
    c.caustics_refractive = False
    scene.render.resolution_x, scene.render.resolution_y = res
    scene.render.resolution_percentage = 100
    scene.render.use_persistent_data = True
    scene.render.image_settings.file_format = "PNG"
    scene.render.film_transparent = False
    vs = scene.view_settings
    vs.view_transform = "AgX"
    for look in ("AgX - Medium High Contrast", "Medium High Contrast", "AgX - Punchy", "Punchy"):
        try:
            vs.look = look
            break
        except Exception:
            continue
    vs.exposure = 0.0


def camera(scene, name, loc, tgt, lens, fstop, ortho=False):
    cd = bpy.data.cameras.new(name)
    cd.lens = lens
    cd.sensor_width = 36
    if fstop:
        cd.dof.use_dof = True
        cd.dof.aperture_fstop = fstop
        cd.dof.focus_distance = (Vector(tgt) - Vector(loc)).length
    co = link(bpy.data.objects.new(name, cd))
    co.location = loc
    d = Vector(tgt) - Vector(loc)
    if name.endswith("top"):
        co.rotation_euler = (0, 0, 0)
    else:
        co.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    scene.camera = co
    return co


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else sys.argv[1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--views", nargs="*", default=["hero"])
    ap.add_argument("--res", nargs=2, type=int, default=[1280, 720])
    ap.add_argument("--samples", type=int, default=96)
    ap.add_argument("--out", default=os.path.join(HERE, "renders"))
    ap.add_argument("--save-blend", default=None)
    ap.add_argument("--glb", default=None)
    ap.add_argument("--speed", type=float, default=38.0, help="m/s for the track tracking shot")
    args, _unknown = ap.parse_known_args(argv)  # tolerate IDE-injected args (Spyder/Jupyter)

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    M = Mats()
    body = build_body(M)
    build_floor(M)
    build_front_wing(M)
    build_rear_wing(M)
    build_halo(M)
    build_driver(M)
    build_mirrors(M)
    build_suspension(M)
    build_wheels(M)
    build_details(M, body)
    setup_render(scene, args.res, args.samples)

    if args.save_blend:
        bpy.ops.wm.save_as_mainfile(filepath=args.save_blend)
    if args.glb:
        export_glb(args.glb)

    os.makedirs(args.out, exist_ok=True)
    if args.views:
        print(f"Rendering {args.views} at {args.res[0]}x{args.res[1]}, {args.samples} samples -> {args.out}", flush=True)
    studio_views = [v for v in args.views if v != "track"]
    if studio_views:
        studio(scene)
        for v in studio_views:
            loc, tgt, lens, f = VIEWS[v]
            camera(scene, "cam_" + v, loc, tgt, lens, f)
            if v == "side" or v == "top":
                scene.render.resolution_x, scene.render.resolution_y = args.res
            scene.render.filepath = os.path.join(args.out, f"w17_{v}.png")
            t = time.time()
            bpy.ops.render.render(write_still=True)
            print(f"rendered {v} in {time.time() - t:.0f}s", flush=True)
    if "track" in args.views:
        for o in list(bpy.data.objects):
            if o.name.startswith(("studio_floor", "key_top", "strip_", "rim_back", "fill_front")):
                bpy.data.objects.remove(o)
        track(scene)
        scene.render.fps = 24
        car = make_car_rig(scene, speed=args.speed, fps=24)
        scene.render.use_motion_blur = args.speed > 0
        scene.render.motion_blur_shutter = 0.5
        loc, tgt, lens, f = VIEWS["track"]
        cam = camera(scene, "cam_track", loc, tgt, lens, f)
        cam.parent = car
        scene.render.resolution_x, scene.render.resolution_y = args.res
        scene.render.filepath = os.path.join(args.out, "w17_track.png")
        t = time.time()
        bpy.ops.render.render(write_still=True)
        print(f"rendered track in {time.time() - t:.0f}s", flush=True)
    print("Done. Images are in:", args.out, flush=True)


def export_glb(path):
    """Bake the paint fields into vertex colours so the livery survives export."""
    body = bpy.data.objects["W17_body"]
    me = body.data
    n = len(me.vertices)
    ds = np.empty(n, np.float32)
    dt = np.empty(n, np.float32)
    me.attributes["d_silver"].data.foreach_get("value", ds)
    me.attributes["d_teal"].data.foreach_get("value", dt)
    silver = np.array([0.50, 0.52, 0.55])
    black = np.array([0.006, 0.007, 0.008])
    teal = np.array([0.0, 0.356, 0.334])
    col = np.where((ds > 0)[:, None], silver, black)
    col = np.where((dt > 0)[:, None], teal, col)
    ca = me.color_attributes.new("Col", "FLOAT_COLOR", "POINT")
    ca.data.foreach_set("color", np.column_stack([col, np.ones(n)]).astype(np.float32).ravel())
    me.color_attributes.active_color = ca
    dec = body.modifiers.new("dec", "DECIMATE")
    dec.ratio = 0.12
    # glTF has no procedural shaders: give the body a vertex-colour paint material
    pm, N, L = new_mat("W17_paint_vc")
    b = N["Principled BSDF"]
    vc = N.new("ShaderNodeVertexColor")
    vc.layer_name = "Col"
    L.new(vc.outputs["Color"], b.inputs["Base Color"])
    b.inputs["Metallic"].default_value = 0.7
    b.inputs["Roughness"].default_value = 0.28
    body.data.materials[0] = pm
    for o in bpy.data.objects:
        o.select_set(o.type in ("MESH", "CURVE", "FONT"))
    bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", export_apply=True, use_selection=True,
                              export_vertex_color="ACTIVE", export_draco_mesh_compression_enable=True,
                              export_draco_mesh_compression_level=6)
    body.data.materials[0] = bpy.data.materials["W17_paint"]
    body.modifiers.remove(dec)


if __name__ == "__main__":
    main()
