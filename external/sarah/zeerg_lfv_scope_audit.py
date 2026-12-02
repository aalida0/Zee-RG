#!/usr/bin/env python3
"""Leading QED dipole self-running and amplitude sensitivity, NOT a full LFV gate."""
import argparse
import json
from pathlib import Path
import numpy as np

ALPHA = 1 / 137.035999
GF = 1.1663788e-5
MW = 80.379

def cx(a):
    z = np.asarray(a)
    return z[..., 0] + 1j*z[..., 1]

def qed_factor(high, low):
    """Fixed-alpha first-order rate factor, hep-ph/0106237; dipole self-running only."""
    if not 0 < low <= high:
        raise ValueError('invalid scales')
    r = 1 - 8*ALPHA/np.pi*np.log(high/low)
    if r <= 0:
        raise ValueError('outside perturbative domain')
    return float(r)

def components(b, v, ml):
    """Leading production mass expansion by physical scalar, for sensitivity only."""
    D = cx(b['D_LR_re_im']); F = np.asarray(b['Fzee_2f'], complex)
    Z = np.asarray(b['rotation_even']); P = np.asarray(b['rotation_charged'])
    M = b['masses']; j, i = 0, 1
    Y = dict(zip(('h','H'), [a*np.diag(ml/v)+bb*D/np.sqrt(2) for a,bb in Z]))
    Y['A'] = 1j*D/np.sqrt(2)
    A = {}; mirror = ml[j]/ml[i]
    for key,L in Y.items():
        E1=L.conj().T@L; E2=L@L.conj().T
        w=ml/ml[i]*(np.log(M[key]**2/ml**2)-1.5)
        X=L.conj().T
        A[key]=np.array([np.sum(X[j,:]*X[:,i]*w)+(E1[j,i]+mirror*E2[j,i])/6,
                         np.sum(L[j,:]*L[:,i]*w)+(E2[j,i]+mirror*E1[j,i])/6])/(16*np.pi**2*M[key]**2)
    H=(D.conj().T@D)[j,i]; G=(F.conj().T@F)[j,i]
    for k,key in enumerate(('h1','h2'),1):
        u,s=P[k,1:]; A[key]=-np.array([u*u*H+mirror*s*s*G,s*s*G+mirror*u*u*H])/(192*np.pi**2*M[key]**2)
    return A

def audit(ref, archive):
    ml=np.array(ref['m_lep']); v=ref['v']; pref=48*np.pi**3*ALPHA/GF**2
    out={'status':'DIAGNOSTIC_ONLY_NO_PHYSICS_ACCEPTANCE','qed_fixed_alpha_mW_rate_factor':qed_factor(MW,ml[1]),'published_LEFT_U_DD_rounded':.94,'cases':{}}
    assert qed_factor(MW,MW)==1 and 0<qed_factor(MW,ml[1])<1
    for name,b in ref['benchmarks'].items():
        row=archive['benchmarks'][name.split('_')[0]]
        if str(row['candidate'])!=str(b['cand']):raise ValueError('candidate mismatch')
        e=row['exact_one_loop_mu_e_gamma']; exact=np.array([cx(e['AL']),cx(e['AR'])]); rate=float(e['rate']); limit=float(row['headroom']['mu_e_g']['limit'])
        if not np.isclose(pref*np.linalg.norm(exact)**2,rate,rtol=1e-10,atol=0):raise ValueError('exact amplitude normalization')
        a=components(b,v,ml); total=sum(a.values()); approx=pref*np.linalg.norm(total)**2
        if not np.isclose(approx,e['production'],rtol=1e-8,atol=0):raise ValueError(('production closure',name,approx,e['production']))
        norm=np.linalg.norm(exact); scale=sum(np.linalg.norm(x) for x in a.values()); kappa=scale/norm
        budget=np.sqrt(limit/pref)-norm
        # Conditional triangle envelope: unknown total shift <= eps * sum of leading scalar-group norms.
        # eps is an explicitly arbitrary stress parameter, not a perturbative error estimate.
        env={str(p):float(pref*(norm+p*scale)**2) for p in (.001,.005,.01,.02,.05)}
        q0=min(b['masses'][k] for k in ('H','A','h1'))
        out['cases'][name]={'candidate':str(b['cand']),'exact_one_loop_BR':rate,'approx_reproduction_BR':float(approx),'limit':limit,'cancellation_index':float(kappa),'relative_total_amplitude_headroom':float(budget/norm),'critical_per_group_relative_stress':float(budget/scale),'stress_upper_BR':env,'qed_mW_dipole_only_BR':float(rate*qed_factor(MW,ml[1])),'qed_published_U_DD_squared_only_BR':rate*.94**2,'qed_Q0_naive_single_scale_BR_illustrative_only':float(rate*qed_factor(q0,ml[1])),'scalar_group_norms_GeV_minus2':{k:float(np.linalg.norm(x)) for k,x in a.items()}}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=audit(json.loads(a.reference.read_text()),json.loads(a.archive.read_text()))
    with a.output.open('x') as f:json.dump(r,f,indent=2)
    print(json.dumps(r,indent=2))
if __name__=='__main__':main()
