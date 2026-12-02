"""Targeted benchmark comparison; no random parameter scan.
Run from root: python validation/compare_complex_benchmarks.py --bench BP1 --matching full-hpole-sym
Default: all five BP records, default matched boundary only. Other variants require explicit work.
"""
import argparse,json,sys,os
from pathlib import Path
import numpy as np
from scipy.integrate import solve_ivp
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gate1'),str(ROOT/'gate2')]
os.environ.setdefault('ZEE_INPUTS','modern2026')
import bench,cert as CE,matched_scales as MS,yukawa_run as YR
from zee import rgfull as F,rgcomplex_audit as C,rgfast2 as R,bfb2,vac

def run(c,g,y,r,Q,mode,rtol,n_per_dec):
    yb,Y1,Y2,f=y; yt=g[3]; gg=g[:3]
    if mode=='A_top':
        z0=np.r_[g,c]; rhs=R.rhs_r(r); quart=lambda z:z[4:]
        ymax=lambda z:max(abs(z[3]),abs(r*z[3]))
    elif mode in ('B_real','C_complex_quartic'):
        z0=F.pack(gg,yt,r*yt,yb,r*yb,Y1,Y2,f,np.r_[c,np.zeros(4)] if mode=='C_complex_quartic' else c)
        rhs=F.rhs;quart=lambda z:F.quartic_c(z[61:]);ymax=F.yukawa_max
    else:
        z0=C.pack(gg,yt,r*yt,yb,r*yb,Y1,Y2,f,c)
        rhs=C.rhs;quart=lambda z:F.quartic_c(z[61:76]);ymax=C.yukawa_max
    t0=np.log(Q);end=np.log(1e16)
    def stop(t,z):return 50.-np.max(np.abs(quart(z)))
    stop.terminal=True
    sol=solve_ivp(rhs,(t0,end),z0,rtol=rtol,atol=rtol*1e-2,dense_output=True,events=stop)
    def bad(z):
        if not np.all(np.isfinite(z)):return 'nonfinite'
        return CE._bad(quart(z)) or ('yukawa' if ymax(z)>np.sqrt(4*np.pi) else None)
    last=t0;status=None
    for t in np.r_[np.arange(t0,end,np.log(10)/n_per_dec),end]:
        if t>sol.t[-1]+1e-12: status='integration';break
        why=bad(sol.sol(t))
        if why:
            if t==t0:status='start:'+why;break
            lo,hi=last,t
            for _ in range(25):
                mid=(lo+hi)/2
                if bad(sol.sol(mid)):hi=mid
                else:lo=mid
            last=lo;status=why;break
        last=t
    good=CE.eligible(CE.variant_status(status))
    samples=[]
    for t in np.linspace(t0,last,41):
        z=sol.sol(t);q=quart(z);row=dict(logQ=float(t/np.log(10)),quartics_real=q.real.tolist(),quartics_imag=q.imag.tolist(),yukawa_max=float(ymax(z)),bfb=float(bfb2.min_vred(q)),unitarity=float(vac.unit_max(q)))
        if mode!='A_top':
            u=C.unpack(z) if mode=='D_complex_quarks' else F.unpack(z)
            row['quark_real']=[float(np.real(a)) for a in u[1:5]]
            row['quark_imag']=[float(np.imag(a)) for a in u[1:5]]
            row['lepton_singular_values']=[np.linalg.svd(a,compute_uv=False).tolist() for a in u[5:8]]
        if mode=='D_complex_quarks':row['projection_residual']=C.rhs(t,z,return_resid=True)
        samples.append(row)
    return dict(log10Lambda=float(last/np.log(10)) if good else None,last_checked=float(last/np.log(10)),failure=status,solver_status=int(sol.status),samples=samples)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--bench',default='all');ap.add_argument('--matching',choices=['tree','ep','full-hpole-sym'],default='full-hpole-sym')
    ap.add_argument('--rtol',type=float,default=1e-7);ap.add_argument('--grid',type=int,default=100)
    ap.add_argument('--output',default='complex_benchmark_comparison.json');a=ap.parse_args()
    cards=json.loads((ROOT/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']
    out={}
    for name,d in cards.items():
        if a.bench!='all' and not name.startswith(a.bench):continue
        x,eta=np.array(d['x']),np.array(d['eta']);sc,c=bench.coup(x,eta);r=-sc['tb']
        Q=max(172.5,min(sc['m1'],sc['mA'],sc['mH']));g=bench.sm_run(Q)
        if a.matching!='tree':
            m=MS.do_match(c,sc,x,eta,Q,g,r,a.matching,1.0);why=MS.match_valid(m)
            if why:out[name]={'matching_failure':why};continue
            c=m['c']
        y=YR.yinit(x,sc,'all')
        out[name]={'boundary':{'Q':Q,'quartics':c.tolist(),'g':list(g)},'modes':{}}
        for mode in ('A_top','B_real','C_complex_quartic','D_complex_quarks'):
            print(name,mode,flush=True)
            out[name]['modes'][mode]=run(c,g,y,r,Q,mode,a.rtol,a.grid)
        Path(a.output).write_text(json.dumps(out,indent=2,default=float))
if __name__=='__main__':main()
