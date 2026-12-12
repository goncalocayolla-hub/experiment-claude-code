import numpy as np
g=9.81; rho=1.20
def band_T(L, L0, F2):
    lam=L/L0
    return 0.0 if lam<=1 else F2*(lam-lam**-2)/1.75
def hammock(d_mm, a=23., T0=3.0, kb=0.12, nb=2, dmax=22., kshell=1.5e5):
    """vertical force (N) of nb crossed bands under the egg, egg tip pushed down d_mm below band plane."""
    if d_mm<=0: return 0.0
    L=np.hypot(a,d_mm); T=T0+kb*2*(L-a)
    F=nb*2*T*d_mm/L
    if d_mm>dmax: F+=kshell*(d_mm-dmax)/1000.
    return F
def sim(v0, mp=0.122, ms=0.015, me=0.060, n=4, F2=5.0, L0=45.0, Ra=62., rl=33., d0=60.,
        eta=0.85, dt=2e-6, T_end=0.30, settle=0.08, kh=4e4,
        ham=dict(), kr=400., r_pre=3.0, out=False):
    mpf=mp-me; dr=Ra-rl; M=mp+ms
    CdA=2*M*g/(rho*v0*v0); kg=3e5; cg=40.
    # equilibrium sag of egg in hammock under retention preload + weight
    ys=yp=ye=0.0; vs=vp=ve=v0
    # find d_eq such that hammock(d)=r_pre (no gravity in steady descent? payload decel=0 so weight acts) 
    d_eq=0.1
    for _ in range(200):
        f=hammock(d_eq,**ham)-(r_pre+me*g*0)
        d_eq-=f/ max(1e-3,(hammock(d_eq+0.01,**ham)-hammock(d_eq,**ham))/0.01); d_eq=max(d_eq,0.01)
    ye=d_eq/1000.
    t=0; res=dict(Fegg=0,smax=-1e9,Fsling=0,Fhook=0,Fret=0,t_Fegg=0,Fegg_main=0,dmax=0); hist=[]
    ground=None; i=0
    while t<settle+T_end:
        s=(yp-ys)*1000.
        L=np.hypot(dr,d0+s); Tb=band_T(L,L0,F2)*n
        if (vp-vs)<0: Tb*=eta
        Fs=Tb*(d0+s)/L if d0+s>0 else 0.0
        Fh=kh*(-s/1000.) if s<0 else 0.0
        d=(ye-yp)*1000.
        Fseat=hammock(d,**ham)
        if Fseat>0: Fseat=max(0.0,Fseat+3.*(ve-vp))
        Fret=max(0.0,r_pre-kr*(ye-yp-d_eq/1000.))
        drag=0.5*rho*CdA*vp*abs(vp)
        damp_s=damp_e=0.0
        if t<settle: damp_s=3.0*(vs-vp); damp_e=1.0*(ve-vp)
        Fg=0.0
        if t>=settle:
            if ground is None: ground=ys
            pen=ys-ground; Fg=max(0.0,kg*pen+cg*vs) if pen>0 else 0.0
        a_s=(ms*g-Fg+Fs-Fh-damp_s)/ms
        a_p=(mpf*g-Fs+Fh+Fseat-Fret-drag+damp_s+damp_e)/mpf
        a_e=(me*g-Fseat+Fret-damp_e)/me
        vs+=a_s*dt; vp+=a_p*dt; ve+=a_e*dt
        ys+=vs*dt; yp+=vp*dt; ye+=ve*dt; t+=dt; i+=1
        if t>=settle:
            tt=t-settle
            if Fseat>res['Fegg']: res['Fegg']=Fseat; res['t_Fegg']=tt
            if tt<0.05: res['Fegg_main']=max(res['Fegg_main'],Fseat)
            res['smax']=max(res['smax'],s); res['Fsling']=max(res['Fsling'],Fs)
            res['Fhook']=max(res['Fhook'],Fh); res['Fret']=max(res['Fret'],Fret); res['dmax']=max(res['dmax'],d)
            if out and i%250==0: hist.append((tt,s,Fs,Fseat,Fret,Fh,vp,vs,d))
    res['d_eq']=d_eq
    if out: res['hist']=np.array(hist)
    return res
