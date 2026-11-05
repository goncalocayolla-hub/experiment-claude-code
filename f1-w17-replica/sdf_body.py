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
# Proportions refined against W17 reference renders and wireframes:
# long slender nose dropping onto the front-wing mainplane, long bulbous
# sidepods with a high shoulder and deep undercut, a tall engine cover that
# stays high all the way back to the rear wing, large airbox with divider.

# Monocoque + nose.  x, cz, hw, hh, r
TUB = [
    (0.99, 0.118, 0.040, 0.024, 0.020),
    (0.88, 0.138, 0.072, 0.040, 0.036),
    (0.62, 0.190, 0.094, 0.066, 0.050),
    (0.30, 0.260, 0.114, 0.100, 0.058),
    (0.00, 0.330, 0.140, 0.140, 0.070),
    (-0.45, 0.370, 0.185, 0.225, 0.085),
    (-0.85, 0.370, 0.228, 0.290, 0.090),
    (-1.30, 0.370, 0.250, 0.292, 0.090),
    (-1.70, 0.360, 0.240, 0.282, 0.090),
    (-2.00, 0.340, 0.200, 0.260, 0.090),
]
# Engine cover spine + airbox (roll hoop top ~0.95 m, the regulation max height)
EC_UP = [
    (-1.50, 0.700, 0.090, 0.095, 0.060),
    (-1.70, 0.790, 0.122, 0.160, 0.080),
    (-2.00, 0.780, 0.140, 0.165, 0.085),
    (-2.40, 0.740, 0.135, 0.160, 0.085),
    (-2.80, 0.680, 0.115, 0.150, 0.080),
    (-3.15, 0.620, 0.088, 0.130, 0.070),
    (-3.45, 0.550, 0.062, 0.110, 0.055),
    (-3.70, 0.480, 0.045, 0.080, 0.040),
]
# Lower engine cover / coke-bottle body
EC_LOW = [
    (-1.80, 0.360, 0.235, 0.280, 0.09),
    (-2.30, 0.350, 0.220, 0.270, 0.09),
    (-2.80, 0.310, 0.170, 0.220, 0.08),
    (-3.20, 0.290, 0.120, 0.180, 0.07),
    (-3.55, 0.290, 0.080, 0.130, 0.06),
]
# Sidepods: high inlet at the cockpit, long bulbous body, deep undercut,
# downwash ramp into the coke bottle.  x, cy, hw, ztop, zbot, r
POD = [
    (-0.98, 0.430, 0.165, 0.630, 0.470, 0.050),
    (-1.20, 0.455, 0.195, 0.645, 0.360, 0.075),
    (-1.60, 0.460, 0.215, 0.620, 0.240, 0.090),
    (-2.00, 0.430, 0.205, 0.570, 0.140, 0.090),
    (-2.40, 0.370, 0.170, 0.480, 0.100, 0.085),
    (-2.80, 0.290, 0.120, 0.370, 0.090, 0.070),
    (-3.10, 0.220, 0.080, 0.290, 0.100, 0.055),
    (-3.25, 0.180, 0.050, 0.240, 0.110, 0.040),
]
# Gearbox fairing + rear impact structure
CRASH = [
    (-3.30, 0.300, 0.070, 0.080, 0.040),
    (-3.70, 0.305, 0.060, 0.068, 0.035),
    (-4.00, 0.310, 0.042, 0.050, 0.025),
]

COCKPIT = dict(c=(-1.27, 0.0, 0.86), h=(0.355, 0.200, 0.360), r=0.06)
INLET = dict(c=(-1.13, 0.440, 0.548), h=(0.170, 0.140, 0.060), r=0.050)
AIRBOX = dict(c=(-1.62, 0.0, 0.840), h=(0.120, 0.074, 0.092), r=0.072)
# engine-cover cooling louvres (vertical gills behind the TeamViewer logo)
LOUVRE_X = [-2.40, -2.445, -2.49, -2.535, -2.58]
LOUVRE = dict(cy=0.205, cz=0.600, h=(0.0075, 0.070, 0.060), r=0.006)


def body_sdf(x1, Y, Z):
    X = x1[:, None, None] if x1.ndim == 1 else x1
    tub = loft(x1, Y, Z, TUB, 0.02)
    ecu = loft(x1, Y, Z, EC_UP, 0.06)
    ecl = loft(x1, Y, Z, EC_LOW, 0.04)
    pod = loft(x1, Y, Z, POD, 0.035, mode="pod")
    crash = loft(x1, Y, Z, CRASH, 0.015)

    d = smin(tub, ecu, 0.05)
    d = smin(d, ecl, 0.08)
    d = smin(d, pod, 0.07)
    d = smin(d, crash, 0.04)
    d = smax(d, -rbox3(X, Y, Z, **COCKPIT), 0.025)
    d = smax(d, -rbox3(X, Y, Z, **INLET), 0.012)
    d = smax(d, -rbox3(X, Y, Z, **AIRBOX), 0.015)
    for lx in LOUVRE_X:
        d = smax(d, -rbox3(X, Y, Z, (lx, LOUVRE["cy"], LOUVRE["cz"]), LOUVRE["h"], LOUVRE["r"]), 0.004)
    return d


def sdf_points(P):
    """Signed distance at arbitrary points P (N,3); body is mirror-symmetric."""
    P = np.asarray(P, dtype=np.float64)
    x = P[:, 0]
    Y = np.abs(P[:, 1])[:, None, None]
    Z = P[:, 2][:, None, None]
    return body_sdf(x, Y, Z)[:, 0, 0]


def normals_at(V, e=0.0015, chunk=200000):
    """Unit outward normals = normalised SDF gradient (central differences)."""
    V = np.asarray(V, dtype=np.float64)
    out = np.empty_like(V)
    for i in range(0, len(V), chunk):
        P = V[i:i + chunk]
        g = np.empty_like(P)
        for k in range(3):
            dp = np.zeros(3)
            dp[k] = e
            g[:, k] = sdf_points(P + dp) - sdf_points(P - dp)
        out[i:i + chunk] = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def surface_hit(origin, direction, max_t=1.2, n=2400):
    """First intersection of a ray with the body surface -> (point, normal)."""
    o = np.asarray(origin, float)
    dvec = np.asarray(direction, float)
    dvec = dvec / np.linalg.norm(dvec)
    t = np.linspace(0, max_t, n)
    P = o[None, :] + t[:, None] * dvec[None, :]
    d = sdf_points(P)
    idx = np.where((d[:-1] > 0) & (d[1:] <= 0))[0]
    if len(idx) == 0:
        return None, None
    i = idx[0]
    f = d[i] / (d[i] - d[i + 1])
    p = P[i] + f * (P[i + 1] - P[i])
    e = 1e-3
    g = np.array([sdf_points([p + np.eye(3)[k] * e])[0] - sdf_points([p - np.eye(3)[k] * e])[0] for k in range(3)])
    return p, g / np.linalg.norm(g)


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
# W17 race livery: chrome-silver nose and chassis top, silver sidepod tops
# carrying five diagonal black stripes, a grey "AMG" panel on the sidepod
# flank under a Petronas-teal shoulder line that sweeps down to the floor,
# gloss-black engine cover (with a silver Mercedes-star pattern added as
# geometry), twin teal pin-lines on the nose, dark panel shut-lines.
POD_FX = [-2.80, -2.30, -1.80, -1.30, -0.97]
POD_FZ = [0.330, 0.420, 0.500, 0.560, 0.572]
SW_X = [-3.05, -2.75, -2.30, -1.80, -1.30, -0.97]
SW_Z = [0.250, 0.300, 0.398, 0.478, 0.546, 0.560]
SW_W = [0.000, 0.012, 0.014, 0.013, 0.010, 0.007]
STRIPE = dict(x0=-2.62, x1=-1.22, k=0.9, period=0.16, half=0.0225)


def _tub_params(x):
    t = np.array(sorted(TUB, key=lambda r: r[0]))
    return [np.interp(x, t[:, 0], t[:, i]) for i in (1, 2, 3)]


def livery_fields(V):
    """Per-vertex signed paint fields (metres).
    d_silver > 0 : chrome silver (else gloss black)
    d_teal   > 0 : Petronas teal
    d_gap    > 0 : panel shut-line"""
    x, y, z = V[:, 0], np.abs(V[:, 1]), V[:, 2]
    cz, hw, hh = _tub_params(x)

    d_nose = np.where(x > -0.92, z - (cz + 0.20 * hh), -1.0)
    tp = np.interp(x, POD_FX, POD_FZ)
    inpod = (y > 0.24) & (x < -0.96) & (x > -2.80)
    d_pod = np.where(inpod, z - tp, -1.0)
    d_panel = np.where(y > 0.45, np.minimum(np.minimum(x + 1.50, -0.99 - x), np.minimum(z - 0.470, 0.536 - z)), -1.0)
    d_silver = np.maximum(np.maximum(d_nose, d_pod), d_panel)

    reg = inpod & (x < STRIPE["x1"]) & (x > STRIPE["x0"]) & (d_pod > 0)
    ph = np.mod(x - STRIPE["k"] * y, STRIPE["period"]) - STRIPE["period"] / 2
    d_str = STRIPE["half"] - np.abs(ph)
    d_silver = np.where(reg & (d_str > -0.01), np.minimum(d_silver, -d_str), d_silver)

    zc = np.interp(x, SW_X, SW_Z)
    w = np.interp(x, SW_X, SW_W)
    d1 = np.where((x > SW_X[0]) & (x < SW_X[-1]) & (y > 0.20), w - np.abs(z - zc), -1.0)
    d2 = np.where((x > -0.92) & (x < 0.95) & (z > cz + 0.35 * hh), 0.0045 - np.abs(y - 0.62 * hw), -1.0)
    d_teal = np.maximum(d1, d2)

    g1 = np.abs(x - 0.02) * np.where(z > 0.18, 1, 99)
    g2 = np.abs(x - (-2.06 + 0.45 * (z - 0.60))) * np.where((z > 0.30) & (x < -1.80), 1, 99)
    g3 = np.abs(z - (0.30 - 0.10 * (x + 1.3))) * np.where((x < -1.30) & (x > -2.6) & (y > 0.30), 1, 99)
    d_gap = 0.0011 - np.minimum(np.minimum(g1, g2), g3)

    P = np.column_stack([x, y, z])
    black = (inside_box(P, INLET["c"], INLET["h"]) |
             inside_box(P, COCKPIT["c"], (COCKPIT["h"][0], COCKPIT["h"][1], 0.33), 0.0) |
             inside_box(P, AIRBOX["c"], AIRBOX["h"]))
    d_silver = np.where(black, -0.05, d_silver)
    d_teal = np.where(black, -0.05, d_teal)
    d_gap = np.where(black, -0.05, d_gap)
    return d_silver.astype(np.float32), d_teal.astype(np.float32), d_gap.astype(np.float32)


if __name__ == "__main__":
    import time
    t = time.time()
    V, F, N = build_body()
    print(len(V), len(F), time.time() - t)
