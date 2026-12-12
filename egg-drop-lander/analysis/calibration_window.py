from drop_model import *
import numpy as np, json
# actual geometry
Ra,rl,d0=62.0,31.5,61.5
mp=0.0135+0.0077+0.0375+0.060+0.003+0.0025+0.002   # cradle+hub+tiles+egg+egg bands+half sling bands+tape
ms=0.0062+0.0117+0.0025
M=mp+ms
print(f"payload {mp*1000:.1f} g, stool {ms*1000:.1f} g, total {M*1000:.1f} g (device {(M-0.06)*1000:.1f} g)")
# terminal velocity / fall from 10 m
def fall(M,CdA,h=10,dt=1e-4,rho=1.2):
    v=x=t=0
    while x<h:
        v+=(g-0.5*rho*CdA*v*v/M)*dt; x+=v*dt; t+=dt
    return v,t
A=0.256**2
for Cd in [1.17,1.05,0.9]:
    v,t=fall(M,Cd*A+0.002); print(f"Cd={Cd}: impact {v:.2f} m/s after {t:.2f} s (free fall would be 14.0 m/s)")
Wp_test=(0.0135+0.0077+0.003)*9.81   # spine without egg/tiles, with egg bands
def reading(s,L0,F2):
    L=np.hypot(Ra-rl,d0+s); return (band_T(L,L0,F2)*(d0+s)/L - Wp_test)/9.81
HAM=dict(T0=6.5,kb=0.35,dmax=25.)
rows=[]
for L0 in [40,44,48,52,56]:
    for F2 in range(12,36,2):
        r=[]
        for v in [5.0,5.6,6.0,6.5]:
            x=sim(v,mp=mp,ms=ms,n=4,F2=F2/4,L0=L0,Ra=Ra,rl=rl,d0=d0,ham=HAM,T_end=0.12)
            r.append((x['smax'],x['Fegg']))
        rows.append(dict(L0=L0,F2=F2,r0=reading(0,L0,F2),r40=reading(40,L0,F2),r80=reading(80,L0,F2),
                         res=r))
json.dump(rows,open('final_rows.json','w'))
print("L0 F2 | start  gap80  gap40 | s,F @5.0  5.6  6.0  6.5")
for d in rows:
    ok = d['res'][3][0]<=112 and d['res'][3][1]<=24 and d['res'][1][1]<=21
    print(f"{d['L0']} {d['F2']:2d} | {d['r0']:4.2f} {d['r40']:4.2f} {d['r80']:4.2f} | "+"  ".join(f"{a:5.1f},{b:4.1f}" for a,b in d['res'])+("  OK" if ok else ""))
