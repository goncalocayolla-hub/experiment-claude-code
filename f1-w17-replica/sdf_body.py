"""
Main bodywork of the W17 replica, built as a signed-distance field (SDF).

Coordinate system (metres): x = longitudinal (front axle at x=0, +x forward),
y = lateral (+y left), z = up (ground plane at z=0).  Rear axle at x=-3.40
(2026 maximum wheelbase).

The monocoque/nose, sidepods, engine cover, airbox and crash structure are
lofts of rounded-rectangle cross-sections.  They are blended with smooth
unions (so they read as one moulded carbon skin) and the cockpit, sidepod
inlets and airbox inlet are carved out with smooth subtractions.  The field
is meshed with marching cubes on one half of the car and mirrored.
"""
import numpy as np
from skimage import measure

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


def build_body(h=0.004):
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


if __name__ == "__main__":
    import time
    t = time.time()
    V, F, N = build_body()
    print(len(V), len(F), time.time() - t)
