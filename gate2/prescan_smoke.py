"""Bounded NO/IO end-to-end implementation test, not a scan or physics witness.
Use verified release inputs. Partial LFV never becomes a physical pass.
"""
import argparse,hashlib,json,math,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gate1'),str(ROOT/'gate2')]
ENV={'ZEE_INPUTS':'modern2026','ZEE_STAT_V2':'1','ZEE_STU':'rpp2026','ZEE_Z95':'1.95996','ZEE_SUMM_LIMIT':'0.0642','ZEE_FLAVOUR_CUTS':'1','ZEE_LFV_FULL':'1','ZEE_MH':'125.13'}
for k,v in ENV.items():
    if os.environ.get(k,v)!=v:raise RuntimeError('conflicting input override: '+k)
    os.environ[k]=v
for k in ('ZEE_NO_CONV','ZEE_STU_LEGACY_HG','ZEE_ARCHIVE_TESTS','ZEE_HB_RATIO_MAX','ZEE_HBDATA','ZEE_HSDATA'):
    if os.environ.get(k) not in (None,'','0'):raise RuntimeError('unexpected override '+k)
import numpy as np
import accept as AC,wp3_boundary as W
from inverse_starts import pmns,masses
from zee import hgmodel as H,neutrino as N,inverse as I,nufit,lfv_full as LF
from pilot_v7 import dump

def strict_inputs(order):
    pins=json.loads((ROOT/'results/release_pins.json').read_text())
    src=Path(os.environ['ZEE_NUFIT_DIR'])
    checked={}
    for tag in ('TByes-NO','TByes-IO'):
        rec=pins['nufit_6_1_sources']['files'][tag]
        p=src/rec['file'];digest=hashlib.sha256(p.read_bytes()).hexdigest()
        if digest!=rec['sha256']:raise RuntimeError('NuFIT source mismatch: '+tag)
        checked[tag]=digest
    subprocess.run([sys.executable,'-I',str(ROOT/'scripts/verify_pins.py'),os.environ['ZEE_DATA']],check=True)
    tag='TByes-'+order
    nufit.build_cache_once(src/pins['nufit_6_1_sources']['files'][tag]['file'],tag,checked[tag])
    H._NF[order]=nufit.NuFit(order)
    import hcoll
    hcoll._tools()
    return checked

def make_point(order):
    # Old BP2 scalar sector is a regression fixture ONLY. Rebuild lepton texture from
    # a deterministic synthetic target; no optimisation or feasible-reference claim.
    d=json.loads((ROOT/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']['BP2_max_htaumu']
    x=np.array(d['x']);eta=np.array(d['eta']);sc=H.scalar_sector(x)
    U=pmns(.306,.56,.022,1.19)
    m=masses(order,.005)*1e-9*np.exp(1j*np.array([0.,.42,-.8]))
    M=U.conj()@np.diag(m)@U.conj().T
    p,ok,Mp=I.reconstruct(M,sc['tb'],sc['m1'],sc['m2'],sc['mu'],root=0,y_et=1e-6)
    if not ok:raise RuntimeError('inverse seed failed')
    x[:11]=p
    back=I.forward(p,sc['tb'],sc['m1'],sc['m2'],sc['mu'])
    err=float(np.max(abs(back-Mp))/np.max(abs(Mp)))
    if err>1e-8:raise RuntimeError('neutrino inverse closure failed')
    return x,eta,err

def evaluate(order,x,eta,full_variants=False,n_vac=80,reference=None):
    if reference is not None and (not math.isfinite(reference)):raise ValueError('nonfinite reference')
    baseline=AC.accept(x,eta,reference,collider=True,n_vac=n_vac,stop_early=False,ordering=order,scope='restricted')
    if 'sc' not in baseline:raise RuntimeError('test seed outside domain')
    sc=baseline['sc'];f,Y=H.unpack(x);M=N.mnu_hg_leading(f,H.M_LEP,Y,sc['tb'],sc['m1'],sc['m2'],sc['mu'])
    osc=N.oscillation_observables(M,order)
    sm=json.loads((ROOT/'external/sarah/zeerg_lfv_reference_sm.json').read_text())
    lfv=LF.fixed_order_observables(x,eta,sm,n=6)
    assert lfv['overall']=='UNRESOLVED' and lfv['omitted']
    assert all(math.isfinite(float(v)) and float(v)>=0 for v in lfv['observables'].values())
    included={k:v for k,v in lfv['screen'].items() if k not in ('h_tau_mu','h_tau_e')}
    if any(v['status']=='NOT_EVALUATED' for v in included.values()):raise RuntimeError('missing selected LFV diagnostic')
    ctl=W.controls(sc);rows={}
    if ctl['domain_ok']:
        c=AC.quartics(sc,eta);r=-sc['tb'];y0=W.YR.yinit(x,sc,'all')
        for s in W.SCHEMES:
            for v in (W.VARIANTS if full_variants else ('default',)):
                rows[s+'/'+v]=W.variant(x,eta,sc,c,r,y0,ctl['Q0'],s,v,100,1e-7)
    a=W.assess(rows)
    return dict(ordering=order,baseline=baseline,oscillation=osc,lfv=lfv,
                included_screen_status='FAIL_INCLUDED' if any(v['status']=='FAIL_INCLUDED' for v in included.values()) else 'BELOW_LIMIT_INCLUDED',
                physical_lfv_status='UNRESOLVED',physical_acceptance=None,production_authorized=False,
                rg_controls=ctl,rg_variants=rows,rg_assessment=a)

def main():
    p=argparse.ArgumentParser();p.add_argument('--ordering',required=True,choices=('NO','IO'));p.add_argument('--output',required=True,type=Path);a=p.parse_args()
    checked=strict_inputs(a.ordering)
    x,eta,err=make_point(a.ordering)
    r=evaluate(a.ordering,x,eta,n_vac=20)
    r.update(neutrino_relative_closure=err,source_hashes=checked,role='IMPLEMENTATION_TEST_ONLY',x=x,eta=eta,commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip())
    dump(a.output,r)
    print(a.ordering,'closure',err,'baseline',r['baseline']['status'],'included LFV',r['included_screen_status'],'physical LFV',r['physical_lfv_status'],'RG',[(k,v['status'],v['log10']) for k,v in r['rg_variants'].items()],flush=True)
    if any(v['status'] in ('numerical_stop','unresolved','match_failed') for v in r['rg_variants'].values()):raise SystemExit('unresolved numeric RG/matching smoke result')
if __name__=='__main__':main()
