"""Plots for the build guide. Run from this folder:  python3 make_plots.py"""
import numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from drop_model import sim, band_T, g
plt.rcParams.update({"font.size":11,"axes.spines.top":False,"axes.spines.right":False})
M=0.1466; A=0.256**2; rho=1.2
# 1) speed vs distance fallen
fig,ax=plt.subplots(figsize=(7,4.2))
for Cd,lab,c in [(1.17,"With canopy (expected, Cd 1.17)","#2f9e6f"),(0.9,"With canopy (pessimistic, Cd 0.9)","#8fc9a8")]:
    v=x=0; xs=[0]; vs=[0]; dt=1e-4
    while x<10:
        v+=(g-0.5*rho*Cd*A*v*v/M)*dt; x+=v*dt; xs.append(x); vs.append(v)
    ax.plot(xs,vs,color=c,lw=2.4,label=f"{lab}: {vs[-1]:.1f} m/s")
h=np.linspace(0,10,200); ax.plot(h,np.sqrt(2*g*h),color="#c0392b",lw=2,ls="--",label="No canopy (free fall): 14.0 m/s")
ax.set_xlabel("Distance fallen (m)"); ax.set_ylabel("Speed (m/s)"); ax.set_title("The canopy cuts impact speed by ~60% (impact energy by ~85%)")
ax.legend(frameon=False,loc="upper left"); fig.tight_layout(); fig.savefig("../images/plot_fall_speed.png",dpi=160)
# 2) force on the egg over time (nominal settings: scale reads ~3.6 kg at 40 mm gap)
fig,ax=plt.subplots(figsize=(7,4.2))
for v,c in [(5.5,"#2f9e6f"),(6.5,"#e8833a")]:
    r=sim(v,mp=0.1262,ms=0.0204,n=4,F2=22/4,L0=48,Ra=62.,rl=31.5,d0=61.5,ham=dict(T0=6.5,kb=0.35,dmax=25.),T_end=0.25,out=True)
    hh=r["hist"]; ax.plot(hh[:,0]*1000,hh[:,3],color=c,lw=2,label=f"Impact at {v} m/s: peak {r['Fegg']:.0f} N, stroke {r['smax']:.0f} mm")
ax.axhspan(30,50,color="#c0392b",alpha=0.12); ax.text(140,39,"typical egg cracking load\n(squeezed between flat plates, ~30-50 N)",color="#c0392b",fontsize=9)
ax.set_xlabel("Time after the legs touch the ground (ms)"); ax.set_ylabel("Force on the egg (N)")
ax.set_ylim(0,52); ax.set_xlim(0,250); ax.legend(frameon=False,loc="upper right",bbox_to_anchor=(1,0.78))
ax.set_title("Force on the egg during landing (simulation)"); fig.tight_layout(); fig.savefig("../images/plot_egg_force.png",dpi=160)
print("plots written")
