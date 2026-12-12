"""Planar (2-D) tilted landing of the lander: stool, payload and egg as separate bodies.

Plane = the vertical plane through two opposite legs (A at +x, C at -x); legs B and D lie out of the
plane at y = +-r and act at x = 0.  Bodies move in x, z and rotate about y.  Sling bands are computed in
3-D (fixed y offsets), so B/D bands are exact for planar motion.

Bodies
  S  stool  (hoop + 4 legs + half the sling bands)          contacts: 4 feet on concrete (penalty + Coulomb friction)
  P  payload (canopy, hub, cradle, tape, hammock bands, half sling bands)   drag on the canopy (terminal speed v0)
  E  egg    point mass, held in P by the hammock (vertical law of analysis/drop_model.py + lateral string
            stiffness 4T/a), retention bands, and the basket rim if it swings too far sideways.
  S-P       hoop tabs resting on the two shoulders (unilateral contact with friction) + 4 sling bands.
Checks against the 1-D model at 0 deg tilt (same band law, hammock law, hysteresis, CdA rule).
Run:  python3 tilt_landing.py <flight_stl_dir>
"""
import sys, math, numpy as np, trimesh, json
from drop_model import band_T, hammock

G, RHO = 9.81, 1.2
HAM = dict(T0=6.5, kb=0.35, dmax=25.)
L0, F2TOT, ETA = 48.0, 21.30, 0.85            # F2TOT gives a 3.5 kg scale reading at the 40 mm gap (80 mm stroke)
SH_X = 0.058 * math.cos(math.pi / 4)          # shoulders (0/180 deg) projected into the leg-diagonal plane
LUG_R, LUG_Z, GRV_Z = 0.0317, -0.054, 0.007
MU_FOOT, MU_SH = 0.5, 0.3
KG, CG, KSH = 3e5, 40.0, 2e4

def mass_props(stl_dir, legs):
    """returns dict for P and S: mass, CoM (x,z) in flight coords (m), inertia about y through CoM."""
    P = {"tiles_f": 0.0375, "hub_f": 0.0077, "cradle_f": 0.0159}
    m = 0; S1 = np.zeros(2); I0 = 0
    for n, mm in P.items():
        me = trimesh.load(f"{stl_dir}/{n}.stl"); me.apply_scale(1e-3); me.density = mm / me.volume
        c = me.center_mass; I = me.moment_inertia
        m += mm; S1 += mm * c[[0, 2]]; I0 += I[1, 1] + mm * (c[0] ** 2 + c[2] ** 2)
    for mm, x, z in [(0.002, 0, 0.144), (0.003, 0, -0.020), (0.0025, LUG_R * 0.7, -0.03)]:
        m += mm; S1 += mm * np.array([0, z]); I0 += mm * (x * x + z * z)
    cP = S1 / m; IP = I0 - m * (cP @ cP)
    # stool: hoop ring + 4 legs as rods (splay beta) + half sling bands
    beta, m_leg, r_top, z_top, z_g = legs["beta"], legs["m_leg"], 0.062, 0.010, -0.176
    pts = [(0.0062, 0.0, 0.014, 0.0062 * 0.061 ** 2 / 2)]   # hoop: ring, I about diameter = m r^2/2
    for ang in (0, 90, 180, 270):
        for k in range(20):
            t = (k + 0.5) / 20; z = z_top + t * (z_g - z_top); r = r_top + (z_top - z) * math.tan(beta)
            x = r * math.cos(math.radians(ang)); pts.append((m_leg / 20, x, z, 0))
    pts.append((0.0025, 0.0, -0.02, 0.0025 * 0.045 ** 2 / 2))
    mS = sum(p[0] for p in pts); cS = np.array([sum(p[0] * p[1] for p in pts), sum(p[0] * p[2] for p in pts)]) / mS
    IS = sum(p[0] * ((p[1] - cS[0]) ** 2 + (p[2] - cS[1]) ** 2) + p[3] for p in pts)
    return dict(mP=m, cP=cP, IP=IP, mS=mS, cS=cS, IS=IS)

class Body:
    def __init__(s, m, I, c):
        s.m, s.I, s.c0 = m, I, np.array(c, float)
        s.X = np.array(c, float); s.V = np.zeros(2); s.phi = 0.0; s.w = 0.0
    def R(s):  return math.cos(s.phi), math.sin(s.phi)
    def pt(s, p):          # p = flight-coord point (x,z) of the body at phi=0
        c, n = s.R(); rx, rz = p[0] - s.c0[0], p[1] - s.c0[1]
        return np.array([s.X[0] + c * rx + n * rz, s.X[1] - n * rx + c * rz])
    def vel(s, p):
        c, n = s.R(); rx, rz = p[0] - s.c0[0], p[1] - s.c0[1]
        return np.array([s.V[0] + s.w * (-n * rx + c * rz), s.V[1] + s.w * (-c * rx - n * rz)])
    def axis_z(s): c, n = s.R(); return np.array([n, c])      # body z axis in world
    def axis_x(s): c, n = s.R(); return np.array([c, -n])

def run(theta_deg, beta_deg, v0=5.52, m_leg=0.0029, T=0.30, dt=2e-6, stl="flight_stl", foot_tie=False, hist=None, k_belt=0.0, r_pre=3.0, rim_r=0.0268, k_belt_v=0.0, frames=None, hoop_c=0.0357):
    beta = math.radians(beta_deg)
    mp = mass_props(stl, dict(beta=beta, m_leg=m_leg))
    P, S = Body(mp["mP"], mp["IP"], mp["cP"]), Body(mp["mS"], mp["IS"], mp["cS"])
    me = 0.060
    r_f = 0.062 + (0.010 + 0.176) * math.tan(beta); r_g = 0.062 + 0.003 * math.tan(beta)
    feet = [((r_f, -0.176), 1.0, "A"), ((-r_f, -0.176), 1.0, "C"), ((0.0, -0.176), 2.0, "BD")]
    lugs = [((LUG_R, 0, LUG_Z), (r_g, 0, GRV_Z)), ((-LUG_R, 0, LUG_Z), (-r_g, 0, GRV_Z)),
            ((0, LUG_R, LUG_Z), (0, r_g, GRV_Z)), ((0, -LUG_R, LUG_Z), (0, -r_g, GRV_Z))]
    Mt = mp["mP"] + mp["mS"] + me; CdA = 2 * Mt * G / (RHO * v0 * v0)
    # egg equilibrium sag in the hammock under the retention preload (as in drop_model.sim)
    deq = 0.1
    for _ in range(200):
        f = hammock(deq, **HAM) - r_pre
        deq -= f / max(1e-3, (hammock(deq + .01, **HAM) - hammock(deq, **HAM)) / .01); deq = max(deq, .01)
    egg_tip0 = -0.026 - deq / 1000                    # egg tip in payload frame at rest
    E = np.array([0.0, egg_tip0]); EV = np.zeros(2)  # track the egg TIP point (rigid offset to egg centre)
    # initial tilt: rotate everything about the origin by theta (+x side down); all falling at v0
    th = math.radians(theta_deg)
    for B in (P, S):
        B.phi = th; c, n = math.cos(th), math.sin(th); rx, rz = B.c0
        B.X = np.array([c * rx + n * rz, -n * rx + c * rz]); B.V = np.array([0, -v0])
    c, n = math.cos(th), math.sin(th); E = np.array([c * E[0] + n * E[1], -n * E[0] + c * E[1]]); EV = np.array([0, -v0])
    Lprev = [None] * 4
    out = dict(F_egg=0, F_lat=0, u_max=0, F_rim=0, stroke=0, d_max=0, foot_N=0, foot_T=0, leg_M=0, slip=0,
               lat_rel=0, phiS_max=0, sh_lift=0, theta=theta_deg, beta=beta_deg)
    settle, ground = 0.08, None; t = 0.0
    while t < settle + T:
        FP = np.array([0, -mp["mP"] * G]); FS = np.array([0, -mp["mS"] * G]); FE = np.array([0, -me * G])
        MP = MS = 0.0
        def addP(p, F):  # force F at payload flight-point p
            nonlocal FP, MP; d = P.pt(p) - P.X; FP = FP + F; MP += d[1] * F[0] - d[0] * F[1]
        def addS(p, F):
            nonlocal FS, MS; d = S.pt(p) - S.X; FS = FS + F; MS += d[1] * F[0] - d[0] * F[1]
        # --- sling bands (3-D length, planar forces) ---
        for i, (lp, gp) in enumerate(lugs):
            a = P.pt((lp[0], lp[2])); b = S.pt((gp[0], gp[2])); dy = gp[1] - lp[1]
            dx, dz = b[0] - a[0], b[1] - a[1]; L = math.sqrt(dx * dx + dy * dy + dz * dz)
            T_ = band_T(L * 1000, L0, F2TOT / 4)
            if Lprev[i] is not None and L < Lprev[i]: T_ *= ETA
            Lprev[i] = L
            f = T_ * np.array([dx, dz]) / L
            addP((lp[0], lp[2]), f); addS((gp[0], gp[2]), -f)
        # --- hoop tabs on shoulders ---
        zP = P.axis_z(); xP = P.axis_x()
        for sx in (SH_X, -SH_X):
            ps = P.pt((sx, 0.010)); hs = S.pt((sx, 0.010))
            pen = -(hs - ps) @ zP                        # hoop point below the shoulder top -> pen > 0
            if pen > 0:
                rv = S.vel((sx, 0.010)) - P.vel((sx, 0.010))
                N = KSH * pen - 20 * (rv @ zP); N = max(N, 0)
                Ft = -MU_SH * N * math.tanh((rv @ xP) / 0.05)
                f = N * zP + Ft * xP
                addS((sx, 0.010), f); addP((sx, 0.010), -f)
                out["sh_lift"] = out["sh_lift"]
        # --- payload hitting the stool sideways: basket lugs vs legs, arms vs hoop ring (stiff plastic contact) ---
        zS_, xS_ = S.axis_z(), S.axis_x(); S0 = S.pt((0.0, 0.0))
        for pp, clear_fn in (((0.0, -0.054), "basket"), ((0.0, None), "hoop")):
            if clear_fn == "basket":
                Bw = P.pt(pp); q = Bw - S0; zz = q @ zS_; lat = q @ xS_
                zloc = zz * 1000; c = (62 + max(0.0, 10 - zloc) * math.tan(beta) - 34) / 1000
                ploc = pp
            else:
                Hw = S.pt((0.0, 0.014)); P0 = P.pt((0.0, 0.0)); q = Hw - P0; along = q @ zP
                lat = -((q - along * zP) @ xS_); c = hoop_c
                ploc = (float(0.0), float(along))   # point on the payload axis at hoop height
            if abs(lat) > c:
                sg = 1 if lat > 0 else -1
                vr = (P.vel(ploc) - S.vel((0.0, 0.014))) @ xS_
                Fc = max(0.0, 1e5 * (abs(lat) - c) + 5 * vr * sg)
                addP(ploc, -sg * Fc * xS_); addS((0.0, 0.014) if clear_fn == "hoop" else (0.0, -0.054), sg * Fc * xS_)
                out["hit_" + clear_fn] = max(out.get("hit_" + clear_fn, 0), Fc)
        # --- egg (tip point) in the payload frame ---
        tipP = P.pt((0.0, egg_tip0)); rel = E - tipP; u = rel @ xP; w = rel @ zP
        vrel = EV - P.vel((0.0, egg_tip0)); du = vrel @ xP; dw = vrel @ zP
        d = deq - w * 1000                                # sag below rest band plane (mm), as in drop_model
        Fv = hammock(d, **HAM)
        if Fv > 0: Fv = max(0.0, Fv - 3.0 * dw)
        Fr = max(0.0, r_pre - 400 * (d - deq) / 1000)
        Tb = HAM["T0"] + HAM["kb"] * 2 * (math.hypot(23, max(d, 0)) - 23)
        k_lat = (4 * Tb / 0.023 if d > 0 else 0) + 2 * Fr / 0.03 + k_belt
        Fl = -k_lat * u - 0.3 * du
        gap = rim_r - 0.0225 * math.sqrt(max(0.0, 1 - ((29 - min(max(d, 0), 29)) / 29) ** 2)) if d > 0 else 1.0
        Frim = 2e4 * (abs(u) - gap) * (1 if u > 0 else -1) if abs(u) > gap else 0.0
        Fbv = -k_belt_v * (d - deq) / 1000 * -1 if k_belt_v else 0.0   # belt friction drag: soft vertical spring about rest
        fE = (Fv - Fr + Fbv) * zP + (Fl - Frim) * xP
        FE = FE + fE; addP((0.0, egg_tip0), -fE)
        if t < settle:
            FE = FE - 1.0 * (EV - P.V); FP = FP + 1.0 * (EV - P.V)
            FS = FS - 3.0 * (S.V - P.V); FP = FP + 3.0 * (S.V - P.V); MS -= 2e-4 * (S.w - P.w); MP += 2e-4 * (S.w - P.w)
        # --- drag on the canopy (vertical; small lateral) ---
        FP = FP + np.array([-0.5 * RHO * CdA * 0.1 * P.V[0] * abs(P.V[0]), -0.5 * RHO * CdA * P.V[1] * abs(P.V[1])])
        # --- feet ---
        if t >= settle:
            if ground is None:
                ground = min(S.pt(fp)[1] for fp, _, _ in feet) - 1e-5
            for fp, wgt, name in feet:
                p = S.pt(fp); pen = ground - p[1]
                if pen > 0:
                    v = S.vel(fp); N = max(0.0, KG * pen - CG * v[1]) * wgt
                    Ft = -MU_FOOT * N * math.tanh(v[0] / 0.05)
                    addS(fp, np.array([Ft, N]))
                    if wgt == 1.0:
                        # leg A/C: axis from foot to socket, splayed in-plane; B/D: friction is fully perpendicular
                        sgn = 1 if fp[0] > 0 else -1
                        ax = np.array([-sgn * math.sin(beta), math.cos(beta)]); c_, n_ = S.R()
                        axw = np.array([c_ * ax[0] + n_ * ax[1], -n_ * ax[0] + c_ * ax[1]])
                        F = np.array([Ft, N]); Fax = F @ axw; Fperp = abs(F[0] * axw[1] - F[1] * axw[0])
                    else:
                        Fax = N / 2; Fperp = abs(Ft) / 2
                    Lfree = 0.186 / math.cos(beta) if wgt == 1.0 else 0.186 / math.cos(beta)
                    out["foot_N"] = max(out["foot_N"], Fax); out["foot_T"] = max(out["foot_T"], Fperp)
                    out["leg_M"] = max(out["leg_M"], Fperp * Lfree)
                    if abs(v[0]) > 0.1: out["slip"] = max(out["slip"], abs(v[0]))
        # --- integrate (semi-implicit Euler) ---
        for B, F_, M_ in ((P, FP, MP), (S, FS, MS)):
            B.V = B.V + F_ / B.m * dt; B.X = B.X + B.V * dt; B.w += M_ / B.I * dt; B.phi += B.w * dt
        EV = EV + FE / me * dt; E = E + EV * dt; t += dt
        if t >= settle:
            Fm = math.hypot(Fv, Fl); out["F_egg"] = max(out["F_egg"], Fm); out["F_lat"] = max(out["F_lat"], abs(Fl))
            out["u_max"] = max(out["u_max"], abs(u) * 1000); out["F_rim"] = max(out["F_rim"], abs(Frim)); out["d_max"] = max(out["d_max"], d)
            # stroke = how far the payload has moved down the stool axis; lateral offset of payload vs stool axis at the basket
            o = P.pt((0, 0)) - S.pt((0, 0)); zS = S.axis_z(); xS = S.axis_x()
            out["stroke"] = max(out["stroke"], -(o @ zS) * 1000)
            ob = P.pt((0, -0.054)) - S.pt((0, -0.054)); out["lat_rel"] = max(out["lat_rel"], abs(ob @ xS) * 1000)
            out["phiS_max"] = max(out["phiS_max"], abs(math.degrees(S.phi)))
            out["phiP_max"] = max(out.get("phiP_max", 0), abs(math.degrees(P.phi)))
            if frames is not None and ground is not None and int(round(t / dt)) % 250 == 0:
                frames.append([round(t - settle, 5), round(float(S.X[0] - ground * 0) * 1000, 2), round(float(S.X[1] - ground) * 1000, 2), round(S.phi, 5),
                               round(float(P.X[0]) * 1000, 2), round(float(P.X[1] - ground) * 1000, 2), round(P.phi, 5),
                               round(u * 1000, 2), round((d - deq), 2), round(math.hypot(Fv + Fbv, Fl), 2), round(abs(Fl), 2),
                               round(-(o @ zS) * 1000, 1), round(float(math.hypot(*P.V)), 2)])
            if hist is not None and ground is not None and int(t / dt) % 500 == 0:
                hist.append((t - settle, math.degrees(S.phi), math.degrees(P.phi), [round(float(S.pt(fp)[1] - ground) * 1000, 1) for fp, _, _ in feet],
                             round(float(S.X[0]) * 1000, 1), round(float(P.X[0]) * 1000, 1), round(-(o @ zS) * 1000, 1), round(float(ob @ xS) * 1000, 1)))
    return out

if __name__ == "__main__":
    stl = sys.argv[1] if len(sys.argv) > 1 else "flight_stl"
    res = []
    for beta in (0, 15):
        for th in (0, 10, 20, 30):
            r = run(th, beta, stl=stl); res.append(r)
            print(f"beta {beta:2d} tilt {th:2d}: egg {r['F_egg']:5.1f} N (side {r['F_lat']:4.1f}, moves {r['u_max']:4.1f} mm, rim {r['F_rim']:4.1f} N)"
                  f" | stroke {r['stroke']:5.1f} mm, payload offset {r['lat_rel']:4.1f} mm | leg axial {r['foot_N']:5.1f} N, side {r['foot_T']:4.1f} N,"
                  f" M {r['leg_M']*1000:5.0f} N.mm, slip {r['slip']:.2f} m/s", flush=True)
    json.dump(res, open("tilt_results.json", "w"), indent=1)
