"""Targeted audit of BP1/BP2/BP5; included rates are not LFV certification.

ZEE_INPUTS=modern2026 ZEE_NUFIT_DIR=... python gate2/audit_lfv_benchmarks.py \
  --output results/validation_higgs_lfv/lfv_benchmarks.json
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'gate2')]
os.environ.setdefault('ZEE_INPUTS','modern2026')
import numpy as np
from zee import hgmodel as H, dipfull as D, lfv_full as L, mu3e as M3, rgfull as RG, rge
from gate2 import dipole_xcheck as XC
from gate2.validate_higgs_width import predictions
from pilot_v7 import dump


def quadratic_parts(parts,rate):
    """Isolated rates and all pairwise interference terms in the same basis."""
    solo={k:rate(v) for k,v in parts.items()}
    interference={a+':'+b:rate(parts[a]+parts[b])-solo[a]-solo[b]
                  for a,b in itertools.combinations(parts,2)}
    total=rate(sum(parts.values()))
    return dict(isolated=solo,interference=interference,total=total,
                closure=total-sum(solo.values())-sum(interference.values()))


def texture_running(Dd,f):
    """Local Yukawa-only beta, in a fixed field basis; not an on-shell vertex."""
    y1=np.diag(np.sqrt(2)*D.M/H.V).astype(complex)
    Y=RG.build_Y(y1,Dd,f,0.,0.,0.,0.)
    b=rge.beta_Y(Y,np.zeros(3),np.zeros(RG.NF))
    b2=(b[6]+1j*b[7])/np.sqrt(2)
    db=np.array([[b2[RG.EC+j,RG.E+i] for j in range(3)] for i in range(3)])
    return dict(beta_D_e_mu=db[0,1],beta_D_mu_e=db[1,0])


def audit():
    source=ROOT/'results/benchmarks_v7batch4_NO.json'
    B=json.loads(source.read_text())['benchmarks']
    result={}
    for name,b in B.items():
        if name.split('_')[0] not in ('BP1','BP2','BP5'): continue
        x,eta=np.array(b['x']),np.array(b['eta']);e=H.evaluate(x,eta=eta)
        sc=e['sc'];f,Y=H.unpack(x);Lam,Dd=H.lepton_couplings(Y,sc)
        mass=dict(h=H.MH,H=sc['mH'],A=sc['mA'])
        al,ar,P=D.amplitudes(Lam,mass,f,Dd,sc,D.charged_trilinears(sc,eta[1],eta[2],eta[4]),parts=True)
        op=L.operators(Lam,mass,Dd,sc); inc=L.lfv_observables(x,eta,with_parts=True)
        pg=op['penguin']; cvparts={}
        for cls in ('photon','Z','box_V','box_S'):
            cvparts[cls]=np.zeros(10,complex)
        for X in 'LR':
            for YY in 'LR':
                n='LR'.index(X)*2+'LR'.index(YY)
                cvparts['photon'][n]=L.E2*L.QF['e']*pg['a'+X]
                cvparts['Z'][n]=-4*np.sqrt(2)*L.GF*L.GZ['e']['LR'.index(YY)]*pg['z'+X]
                cvparts['box_V'][n]=op['box_V'][(X,YY)]
                cvparts['box_S'][4+n]=op['CS'][(X,YY)]
        cvparts['dipole']=np.r_[np.zeros(8),al[0,1],ar[0,1]]
        keys=[(a,c) for a in 'LR' for c in 'LR']
        m3rate=lambda v:M3.br(dict(zip(keys,v[:4])),dict(zip(keys,v[4:8])),AL=v[8],AR=v[9])
        m3parts=quadratic_parts(cvparts,m3rate)
        conversion={}
        for target in ('Au','Al'):
            comp=L.conversion_amplitudes(op['CQ'],al[0,1],ar[0,1],target)
            parts={k:np.array([comp[X][k] for X in 'LR']) for k in ('dipole','vector')}
            pref=2*L.GF**2*D.M[1]**5/L.NUC[target]['cap']
            conversion[target]=dict(amplitudes=comp,**quadratic_parts(parts,lambda v:pref*np.vdot(v,v).real))
        radiative={}
        for nm,(j,i) in dict(mu_e_g=(0,1),tau_mu_g=(1,2),tau_e_g=(0,2)).items():
            norm=1 if i==1 else H.BR_TAU_LNUNU[j]
            pref=norm*48*np.pi**3*L.ALPHA/L.GF**2
            parts={k:np.array([v[0][j,i],v[1][j,i]]) for k,v in P.items()}
            rate=lambda v:pref*np.vdot(v,v).real
            hw=parts['bzHW'];base=sum(v for k,v in parts.items() if k!='bzHW')
            aa=np.vdot(hw,hw).real
            smin=float(np.clip(-np.vdot(base,hw).real/aa,-1,1)) if aa else 0.
            radiative[nm]=dict(**quadratic_parts(parts,rate),
                HW_nominal=rate(base+hw),HW_off=rate(base),HW_reversed=rate(base-hw),
                HW_min=rate(base+smin*hw),HW_max=max(rate(base-hw),rate(base+hw)),s_min=smin)
        # Distinct Feynman-parameter / Dirac-matrix reference, retaining external masses.
        a=np.zeros((3,3),complex);c=a.copy();fit_resid=0.
        for p in Lam:
            aa,cc,res=XC.neutral_loop(Lam[p],mass[p],D.M);a+=aa;c+=cc;fit_resid=max(fit_resid,res)
        z=np.zeros((3,3),complex);ac=z.copy();bc=z.copy()
        cp,sp=np.cos(sc['phi']),np.sin(sc['phi'])
        for ms,u,v in ((sc['m1'],cp,sp),(sc['m2'],-sp,cp)):
            # Distinct neutrino helicities: no D--f interference for m_nu=0.
            for ca,cb in ((u*Dd,z),(z,v*2*f)):
                aa,bb,res=XC.charged_loop(ca,cb,ms,D.M);ac+=aa;bc+=bb;fit_resid=max(fit_resid,res)
        ae=a+ac;be=c+bc
        exact_rate=48*np.pi**3*L.ALPHA/L.GF**2*(abs(ae[0,1])**2+abs(be[0,1])**2)
        _,col,_=predictions(x,eta)
        H.apply_higgs_widths(e['obs'],col)
        limits={k:H.BOUNDS[k][0] for k in H.LFV_RECORD_KEYS}
        values={k:e['obs'][k] for k in H.LFV_RECORD_KEYS}
        values['CR_Al']=inc['CR_Al']
        headroom={k:dict(limit=limits[k],rate_ratio=v/limits[k],
                    remaining_rate_fraction=1-v/limits[k],
                    triangle_amplitude_budget=np.sqrt(limits[k])-np.sqrt(v))
                  for k,v in values.items() if k in limits}
        # Nonzero spurions disprove a general 'tree mu-e zero => penguin zero' claim.
        spurion=Dd@Dd.conj().T@Dd
        result[name.split('_')[0]]=dict(candidate=b['cand'],x=x,eta=eta,masses=mass,sc=sc,
            observables_included=values,headroom=headroom,radiative=radiative,
            mu3e_components=m3parts,conversion_components=conversion,
            operators=op, f=f,D=Dd,Lambda=Lam,
            yukawa_cubic_spurion=dict(e_mu=spurion[0,1],mu_e=spurion[1,0]),
            texture_running=texture_running(Dd,f),
            tau_dipole_dominance_diagnostics={
                nm:L.ALPHA/(3*np.pi)*(np.log(D.M[2]**2/D.M[j]**2)-11/4)*e['obs'][rad]
                for nm,j,rad in [('tau_3mu',1,'tau_mu_g'),('tau_3e',0,'tau_e_g')]},
            exact_one_loop_mu_e_gamma=dict(rate=exact_rate,production=e['obs']['mu_e_g'],
                ratio=exact_rate/e['obs']['mu_e_g'],fit_residual=fit_resid,
                AL=ae[0,1],AR=be[0,1],below_limit=bool(exact_rate<=limits['mu_e_g'])),
            eligibility='UNRESOLVED',omitted=list(H.OMITTED_LFV),
            extra_unresolved=['complete tau three-body and semileptonic LFV audit',
                              'renormalised scalar mu-e-S vertex and its finite input scheme',
                              'off-diagonal/mixed charged-scalar Barr-Zee uncertainty not bounded'])
    return dict(status='UNRESOLVED',benchmarks=result,source=str(source.relative_to(ROOT)),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        approximation='included one-loop non-dipole amplitudes; selected two-loop dipoles; no LFV promotion',
        experimental_limits_date='2026-12-02',
        aluminium_limit=None,aluminium_note='prediction only; no Al observed bound adopted')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();r=audit();dump(args.output,r)
    for name,b in r['benchmarks'].items():
        print(name,b['eligibility'],b['observables_included'],flush=True)
