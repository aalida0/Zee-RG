"""WP3: bounded-scope, one-loop RG study with controlled boundary sensitivity.

The tree-level mass inversion at Q0=max(BSM masses, mt) is the central
boundary, not a physical pole-to-MSbar conversion. EP and the existing
hpole-sym prescription are comparison boundaries only. No new renormalisation
framework, sequential EFT, two-loop matching or LFV evaluator.
Run only after the WP2 complex-flow branch has been integrated.
"""
import argparse,json,math,os,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gate1'),str(ROOT/'gate2')]
os.environ.setdefault('ZEE_INPUTS','modern2026')
import bench,cert as CE,matched_scales as MS,yukawa_run as YR
from zee import rgstatus as RS,matching_full as MF,bfb2,vac
RG_VERSION='complex_quarks_and_quartics_v1'
SCHEMES=('tree','ep','full-hpole-sym')
VARIANTS=('default','scale_x2','sm_yt_1.02','sm_yt_0.98','sm_gs_1.03','sm_gs_0.97')
# Hierarchy limit is a proposed conservative domain restriction, NOT a derived bound.
MAX_RATIO=3.
TRILINEAR={'eps_loop':.03,'eps_scatt':.1,'dlam':.15}

def controls(sc):
    masses=np.array([sc[k] for k in ('m1','m2','mA','mH')],float)
    if not np.all(np.isfinite(masses)) or np.min(masses)<=0:
        raise ValueError('invalid physical masses')
    ratio=float(masses.max()/masses.min());Q0=max(172.5,float(masses.max()))
    ind=RS.trilinear_indicators(sc)
    return dict(Q0=Q0,mass_ratio=ratio,max_threshold_log=float(2*np.log(ratio)),
                trilinear=ind,domain_ok=ratio<=MAX_RATIO and all(ind[k]<=v for k,v in TRILINEAR.items()))

def boundary_inputs(Q0,label):
    Q=Q0*(2 if label=='scale_x2' else 1);sm=np.array(bench.SM_MT,float)
    if label.startswith('sm_'):
        _,kind,factor=label.split('_');sm[3 if kind=='yt' else 2]*=float(factor)
    return Q,bench.sm_run(Q,start=tuple(sm))

def variant(x,eta,sc,c,r,y0,Q0,scheme,label,grid,rtol):
    Q,g=boundary_inputs(Q0,label);row=dict(Q=float(Q),scheme=scheme,variant=label,rg_implementation=RG_VERSION)
    cc=c
    if scheme!='tree':
        m=MS.do_match(c,sc,x,eta,Q,g,r,scheme,1.0);why=MS.match_valid(m)
        if why is not None:
            return dict(row,status='match_failed',log10=None,reason=why)
        cc=m['c'];row.update(match_resid=float(m['resid']),delta=np.asarray(m['delta'],float).tolist(),
                             max_abs_delta=float(np.max(np.abs(m['delta']))))
        if scheme=='full-hpole-sym' and label=='default':
            try:row['offdiag_pole_residual_over_v2']=MF.pole_residual(m,c,sc,Q,g[:3],g[3],r)
            except Exception as exc:row['pole_diagnostic_error']=str(exc)
    row.update(boundary_bfb=float(bfb2.min_vred(cc,refine=4)),boundary_unitarity=float(vac.unit_max(cc)))
    # Full dense validation of the boundary, before following the RG trajectory.
    if not all(math.isfinite(row[k]) for k in ('boundary_bfb','boundary_unitarity')):
        return dict(row,boundary_bfb=None,boundary_unitarity=None,status='unresolved',log10=None)
    if row['boundary_bfb']<=bench.BFB_TOL:
        return dict(row,status='unresolved' if abs(row['boundary_bfb'])<=bench.BFB_TOL else 'boundary_failure',log10=None)
    reach,fail,sol=YR.run_full(cc,np.log(Q),r,np.asarray(g,float),y0,rtol=rtol,n_per_dec=grid,complex_flow=True)
    status=CE.variant_status(fail)
    if YR.run_full.proj>1e-9:status='numerical_stop'
    row.update(status=status,reason=fail,log10=float(reach) if CE.eligible(status) else None,
               closure_residual=float(YR.run_full.proj))
    return row

def assess(records,schemes=SCHEMES,variants=VARIANTS,target=12.):
    keys=[f'{s}/{v}' for s in schemes for v in variants]
    rows=[records.get(k,{}) for k in keys]
    defined=[r['log10'] for r in rows if r.get('rg_implementation')==RG_VERSION and CE.eligible(r.get('status')) and r.get('log10') is not None and math.isfinite(r['log10'])]
    failed=[k for k,r in zip(keys,rows) if r.get('rg_implementation')==RG_VERSION and (r.get('status')=='boundary_failure' or
            (r.get('log10') is not None and r['log10']<target and CE.eligible(r.get('status'))))]
    complete=len(defined)==len(keys)
    return dict(complete=complete,minimum_log10=min(defined) if complete else None,
                maximum_log10=max(defined) if complete else None,missing_or_unresolved=[k for k,r in zip(keys,rows) if r.get('rg_implementation')!=RG_VERSION or not CE.eligible(r.get('status')) or r.get('log10') is None or not math.isfinite(r['log10'])],
                tier_status='FAIL' if failed else ('PASS' if complete else 'UNRESOLVED'),failed=failed,
                interpretation='RG_BOUNDARY_ONLY_NOT_FULL_PHYSICS_ACCEPTANCE')

def main():
    if getattr(YR,'RG_IMPLEMENTATION',None)!=RG_VERSION:
        raise SystemExit('WP2 corrected complex RG is required; legacy records cannot be promoted.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--bench',default='all');ap.add_argument('--grid',type=int,default=100)
    ap.add_argument('--rtol',type=float,default=1e-7);ap.add_argument('--default-only',action='store_true')
    ap.add_argument('--target',type=float,default=12.);ap.add_argument('--output',default='wp3_boundary_validation.json')
    a=ap.parse_args();cards=json.loads((ROOT/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']
    labels=('default',) if a.default_only else VARIANTS;out={}
    for name,d in cards.items():
        if a.bench!='all' and not name.startswith(a.bench):continue
        x=np.asarray(d['x']);eta=np.asarray(d['eta']);sc,c=bench.coup(x,eta);r=-sc['tb']
        row=dict(controls=controls(sc),variants={});out[name]=row
        if row['controls']['domain_ok']:
            y0=YR.yinit(x,sc,'all')
            for scheme in SCHEMES:
                for label in labels:
                    k=f'{scheme}/{label}'
                    row['variants'][k]=variant(x,eta,sc,c,r,y0,row['controls']['Q0'],scheme,label,a.grid,a.rtol)
                    print(name,k,row['variants'][k]['status'],row['variants'][k]['log10'],flush=True)
                    Path(a.output).write_text(json.dumps(out,indent=2,allow_nan=False))
            row['assessment']=assess(row['variants'],target=a.target)
            # Default-only is diagnostic: missing variants must remain unresolved.
        else:row['assessment']=dict(tier_status='OUTSIDE_RESTRICTED_DOMAIN',complete=False)
        Path(a.output).write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':main()
