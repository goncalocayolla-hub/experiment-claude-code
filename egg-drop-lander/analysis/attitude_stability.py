"""Pitch-attitude stability of the lander during the 10 m fall (planar rigid-body model).

Question answered: if the lander is released tilted (or with a spin, or upside down),
does it turn canopy-up and is it near level when the legs touch the ground?

Model (x horizontal, z up, pitch angle th about the y axis, th=0 = canopy up):
  * Mass properties from the flight-coordinate meshes (scaled to printed masses) + 60 g egg + bands/tape.
  * Canopy = flat 256 mm square plate. Normal force N = 0.5*rho*V^2*A*C_N(alpha), alpha = angle between
    the local airflow and the plate plane, C_N(alpha) = 1.17*sin(alpha) (Hoerner-type flat-plate fit).
    Centre of pressure moves from the quarter-chord (alpha->0) to the plate centre (alpha=90 deg):
    x_cp/c = 0.25 + 0.25*alpha/90 deg, on the leading side.  Local velocity at the CP includes omega x r,
    so the plate also gives rotational damping.  Small edge friction drag on the plate is ignored.
  * Lower body (egg, basket, stool) = point drag CdA = 0.006 m^2, deliberately generous; it sits
    upstream of the CoM in upright flight and therefore DESTABILISES.  Included as a penalty.
Run:  python3 attitude_stability.py  path/to/flight_stls  (needs trimesh, numpy, matplotlib)
"""
import sys, numpy as np, trimesh, json

D = sys.argv[1] if len(sys.argv) > 1 else "flight_stl"
parts = {  # name: printed mass (kg)
    "tiles_f": 0.0375, "hub_f": 0.0077, "cradle_f": 0.0145, "hoop_f": 0.0062, "legs_f": 0.0117, "egg_f": 0.060}
m_tot = 0; S1 = np.zeros(3); I_o = 0.0  # inertia about the y axis through origin: sum m (x^2+z^2)
for n, m in parts.items():
    mesh = trimesh.load(f"{D}/{n}.stl"); mesh.apply_scale(1e-3)
    mesh.density = m / mesh.volume
    mp = mesh.mass_properties
    c = mp["center_mass"]; I = mp["inertia"]  # inertia about its own CoM
    m_tot += m; S1 += m * c
    I_o += I[1, 1] + m * (c[0] ** 2 + c[2] ** 2)
# point masses: sling bands, hammock+retention bands, tape
for m, x, z in [(0.006, 0.045, -0.025), (0.003, 0.0, -0.020), (0.002, 0.0, 0.144)]:
    m_tot += m; S1 += m * np.array([0, 0, z]); I_o += m * (x * x + z * z)
cg = S1 / m_tot
Icg = I_o - m_tot * (cg[0] ** 2 + cg[2] ** 2)
z_plate = 0.1441 - cg[2]                  # plate centre above CoM
z_low = -0.10 - cg[2]                     # lower-body drag point below CoM
A, c, rho, g = 0.256 ** 2, 0.256, 1.2, 9.81
CdA_low = 0.006
print(f"total mass incl. egg {m_tot*1000:.1f} g, CoM z = {cg[2]*1000:.1f} mm (flight coords), "
      f"canopy {z_plate*1000:.0f} mm above CoM, I_cg = {Icg*1e6:.0f} g*cm^2/10 ... {Icg:.3e} kg m^2")

def rot(th):  # body -> world
    return np.array([[np.cos(th), np.sin(th)], [-np.sin(th), np.cos(th)]])  # columns: body x, body z

def deriv(s):
    x, z, th, vx, vz, w = s
    R = rot(th); ex, ez = R[:, 0], R[:, 1]       # body axes in world (x,z)
    F = np.array([0.0, -m_tot * g]); M = 0.0
    # --- canopy plate ---
    r_c = ez * z_plate
    # 2D cross: rotation about +y maps (x,z)->(z,-x); w*y x r = w*(r_z, -r_x)
    v_c = np.array([vx, vz]) + w * np.array([r_c[1], -r_c[0]])
    V = np.hypot(*v_c)
    if V > 1e-6:
        vn = v_c @ ez; vt = v_c @ ex             # normal / in-plane components
        alpha = np.arcsin(min(1, abs(vn) / V))
        CN = 1.17 * np.sin(alpha)
        N = -np.sign(vn) * 0.5 * rho * V * V * A * CN * ez     # opposes the normal component
        lead = np.sign(vt) if abs(vt) > 1e-9 else 0.0          # leading edge is in the direction of motion
        xcp = (0.5 - (0.25 + 0.25 * alpha / (np.pi / 2))) * c * lead
        r_cp = r_c + ex * xcp
        F += N; M += r_cp[1] * N[0] - r_cp[0] * N[1]           # (r x F)_y = z*Fx - x*Fz
    # --- lower body point drag ---
    r_l = ez * z_low
    v_l = np.array([vx, vz]) + w * np.array([r_l[1], -r_l[0]])
    Vl = np.hypot(*v_l)
    Fl = -0.5 * rho * CdA_low * Vl * v_l
    F += Fl; M += r_l[1] * Fl[0] - r_l[0] * Fl[1]
    return np.array([vx, vz, w, F[0] / m_tot, F[1] / m_tot, M / Icg])

def drop(th0_deg, w0=0.0, h=10.0, dt=2e-4):
    s = np.array([0, 0, np.radians(th0_deg), 0, 0, w0]); t = 0; T = [0]; TH = [th0_deg]; Z = [0]
    while s[1] > -h and t < 6:
        k1 = deriv(s); k2 = deriv(s + dt / 2 * k1); k3 = deriv(s + dt / 2 * k2); k4 = deriv(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4); t += dt
        T.append(t); TH.append(np.degrees(s[2])); Z.append(s[1])
    TH = np.array(TH)
    # wrap to (-180,180]
    THw = (TH + 180) % 360 - 180
    return dict(t=np.array(T), th=THw, z=np.array(Z), v=np.hypot(s[3], s[4]), th_imp=THw[-1], drift=s[0])

if __name__ == "__main__":
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    cases = [(5, 0), (10, 0), (20, 0), (30, 0), (45, 0), (90, 0), (0, 0.5), (0, 1.0), (0, 2.0)]
    out = []
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    for th0, w0 in cases:
        r = drop(th0, w0)
        fell = -r["z"]; m = fell >= 7.0
        late = np.abs(r["th"][m]).max()
        out.append(dict(release_tilt_deg=th0, release_spin_rad_s=w0, impact_tilt_deg=round(float(r["th_imp"]), 1),
                        max_tilt_last_3m_deg=round(float(late), 1), impact_speed=round(float(r["v"]), 2),
                        drift_m=round(float(r["drift"]), 2)))
        lab = f"released at {th0}°" if w0 == 0 else f"level, flicked {w0:.1f} rad/s"
        if th0 <= 45 and w0 <= 1.0:   # the 90-deg release flips over once; reported in the table, not drawn
            ax.plot(fell, r["th"], lw=1.4, label=lab)
        print(out[-1])
    ax.axhspan(-15, 15, color="g", alpha=0.08)
    ax.set_xlabel("distance fallen (m)"); ax.set_ylabel("tilt (°), 0 = canopy up"); ax.set_xlim(0, 10); ax.set_ylim(-50, 50)
    ax.set_title("Tilt during the 10 m fall (model): stable, but the swing dies out slowly"); ax.grid(alpha=0.3)
    ax.legend(fontsize=7, ncol=2); fig.tight_layout(); fig.savefig("plot_attitude.png")
    json.dump(dict(mass_g=m_tot * 1000, cg_z_mm=cg[2] * 1000, Icg=Icg, cases=out), open("attitude_results.json", "w"), indent=1)
