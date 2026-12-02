#!/usr/bin/env python3
"""Bosonic 2HDM reference (arXiv:2410.17313v4) and Zee projection diagnostics.
No claim of a gauge-complete mixed-singlet result. No production import.
"""
import argparse,json,math
from pathlib import Path
import mpmath as mp
import numpy as np
from zeerg_barr_zee_audit import ALPHA,SW2,CW2,MW,MZ,GF,LN,old_W,old_HW56,cx,ser,new_kernel

def phi2(x,y):
    # Davydychev-Tausk function, e.g. arXiv:2512.17695 Eq.123.
    l=mp.sqrt((1-x-y)**2-4*x*y)
    if abs(l)<mp.mpf('1e-30'):
        raise ValueError('threshold requires dedicated limiting formula')
    a=(1+x-y-l)/2; b=(1-x+y-l)/2
    return mp.re((2*mp.log(a)*mp.log(b)-mp.log(x)*mp.log(y)-2*mp.polylog(2,a)-2*mp.polylog(2,b)+mp.pi**2/3)/l)

def phi(x):
    return 8*mp.log(2) if x==mp.mpf('.25') else phi2(x,x)

def f7(x,s):
    l=mp.log(x)
    return ((16*x**4+4*x**3-(2+s*24)*x*x+s*(18*x-3))/(4*x**3)*phi(x)
        +(8*x*x-2*x-s*3)/(2*x)
        -(4*x**5+3*x**4-(1+s*3)*x*x+s*(12*x-3))/x**3*mp.polylog(2,1-x)
        -(8*x**5+6*x**4-s*(12*x-3))/(12*x**3)*mp.pi**2
        -l*l*(8*x**5+6*x**4-(2+s*6)*x*x+s*(12*x-3))/(4*x**3)
        +l*(4*x*x+x+s*3)/x)

def f8a(x,y):return mp.log(x)*(1+2*x*y)/(y*(x-1))
def f8b(x,y):return (12*y*y-16*y+3)/(1-x)*x*phi(y)+mp.log(x)*(10*x*y+1)/(1-x)+(12*x*x*y*y-16*x*y+3)/(x-1)*phi(x*y)
def f8c(x):return (12*x*x-16*x+3)*phi(x)-2*(mp.log(x)+2)*(6*x+1)
def f8d(x):
    l=mp.log(x)
    return (4*x*x+3*x)/9*mp.pi**2+l*l*(8*x**3+6*x*x-2)/(6*x)-l*8*(x+1)/3+(8*x**4+6*x**3-2*x-3)/(3*x*x)*mp.polylog(2,1-x)+(2*x**3-19*x*x-4*x+3)/(6*x*x)*phi(x)-(8*x-5)/3

def f8e(x,y):
    l=mp.log(x);r=mp.log(y)
    a=x**3*y*(3-y)+3*x*x*y*y-x*(3*y*y+4*y+1)+y*y+y
    b=x**3*y*(y*y-4*y+3)-3*x*x*y*y*(y-1)+x*y*y*(3*y+1)-y**3
    c=x**4*y*(3-y**3+5*y*y-7*y)+x**3*y**3*(4*y-8)-x*x*y*y*(6*y*y-y+1)+x*y**3*(4*y+2)-y**4
    return (l*l*a/(2*x**3)+l*r*b/(2*x**3*(y-1))+l*(y-x*y-x)/(x*x)+r*(x*x*(1+7*y-2*y*y)+x*y*(4*y+1)-2*y*y)/(2*x*x*(y-1))
        +c/(2*x**4*(y-1))*phi2(y,y/x)+(x**3*y*(3-y)+3*x*x*y*y-x*y*(3*y+4)+y*(y+1))/x**3*mp.polylog(2,1-x)
        +(4*x**3+6*x*x-6*x+1)*y/(2*x**3*(y-1))*phi(x)+(x*y*(2-x)+x-y)/(x*x))

def f11(x,y):
    l=mp.log(x);r=mp.log(y)
    return (r*l*(y*x-x*x+2*x-1)/(y*y*(y-x))+r*(2*x-y-2)/(y*(y-x))+l*l*(2*x-1)/(x*x*(x-y))
        +l*(y*x+2*y-2*x*x)/(x*y*(y-x))+2*(x-1)/(y*x)
        +(2*y*x*x-y*y*x-y*x-y-x**3+3*x*x-3*x+1)/(y*y*x*(y-x))*phi2(y/x,1/x)
        +2*(y-2*y*x+x**3-2*x*x+x)/(y*y*x*x)*mp.polylog(2,1-x)+(2*x*x-4*x+1)/(x*x*(x-y))*phi(x))

def doublet(mass,Z,v,mch,lam):
    # Eqs 59,60,65 of v4 literally, including printed e in kinetic terms.
    # Return coefficient of D[J,I]/m_I (and conjugate D[I,J]/m_I).
    # No additional charged-singlet projection at this stage.
    al=mp.mpf(ALPHA); sw=mp.mpf(SW2);cw=1-sw;e=mp.sqrt(4*mp.pi*al);s=mp.sqrt(sw);c=mp.sqrt(cw);ve=(-mp.mpf('.5')+2*sw)/(s*c);ae=mp.mpf('.5')/(s*c)
    out=dict.fromkeys(('hZ','8a','8b','8c','8d','8e','potentialW'),mp.mpf(0))
    for p,(a,b) in Z.items():
        if p=='A':continue
        a,b=mp.mpf(a),mp.mpf(b);mz=mp.mpf(MZ);mw=mp.mpf(MW);m=mp.mpf(mass[p]);ch=mp.mpf(mch);x=mz*mz/(m*m);y=mw*mw/(m*m);z=mw*mw/(ch*ch)
        common=-a*b/(8*mp.pi**2*mp.sqrt(2)) # c -> A and rho -> D/sqrt2
        out['hZ']+=common*(-e*al/(48*mp.pi*s*c*mz))*(ve*ve*f7(x,1)+ae*ae*f7(x,-1))
        out['8a']+=common*e*al*ve/(32*mp.pi*mz)*f8a(x,cw)
        out['8b']+=common*e*al*ve/(32*mp.pi*sw*mz)*f8b(x,cw)
        out['8c']+=common*e*al/(16*s*mp.pi*mw)*f8c(y)
        out['8d']+=common*e*al/(32*s**3*mp.pi*mw)*f8d(y)
        out['8e']+=common*e*al/(32*s**3*mp.pi*mw)*f8e(y,z)
        out['potentialW']+=-al*mp.mpf(v)*b*mp.mpf(lam[p])/(256*sw*mp.pi**3*mp.sqrt(2)*m*m)*f11(ch*ch/(m*m),y)
    return {k:float(w) for k,w in out.items()}

def audit(b,v,ml):
    Zm=np.array(b['rotation_even']);Z={'h':tuple(Zm[0]),'H':tuple(Zm[1])};m=b['masses'];P=np.array(b['rotation_charged'])[1:,1:];U=P[:,0];S=P[:,1];mk=np.array([m['h1'],m['h2']]);l=b['quartics'];mu=math.sqrt(2)*U[0]*S[0]*(mk[1]**2-mk[0]**2)/v
    tri={p:P@np.array([[a*l[2]+bb*l[6],-a*mu/(math.sqrt(2)*v)],[-a*mu/(math.sqrt(2)*v),a*l[7]+bb*l[9]]])@P.T for p,(a,bb) in Z.items()}
    # Pure-doublet reference: construct two separate unmixed charged mass choices.
    # These are algebraic tests, not physical refits or additional scan points.
    lam={p:a*l[2]+bb*l[6] for p,(a,bb) in Z.items()};pure=[]
    for k in mk:
        rr=doublet(m,Z,v,k,lam);old5,old6=old_HW56(m,Z,{p:np.diag([w,0.]) for p,w in lam.items()},np.array([1.,0.]),np.array([k,2*k]),v)
        pure.append({'charged_mass':float(k),'paper':rr,'legacy_W':old_W(m,Z,v),'legacy_HW5':old5,'legacy_HW6':old6,'HW6_relative':abs(old6-rr['potentialW'])/max(abs(old6),abs(rr['potentialW']),1e-100)})
    # Candidate projection ONLY for testing the size of the 2HDM kinetic
    # reference: terms independent of m_ch sum once; charged-mass terms
    # weighted by U^2. No proof this replaces all Zee kinetic diagrams.
    projected={key:float(sum(U[i]**2*pure[i]['paper'][key] for i in range(2))) for key in ('hZ','8a','8b','8c','8d','8e')}
    w=old_W(m,Z,v);h5,h6=old_HW56(m,Z,tri,U,mk,v)
    h6diag=old_HW56(m,Z,{p:np.diag(np.diag(a)) for p,a in tri.items()},U,mk,v)[1]
    # No off-diagonal Z loop function inferred from diagonal expression.
    gz=np.outer(U,U)/2-SW2*np.eye(2)
    offdiag_weights={p:float(2*tri[p][0,1]*gz[0,1]) for p in Z}
    return {'unmixed_tests':pure,'projected_kinetic_candidate':projected,'projected_kinetic_sum':sum(projected.values()),'legacy_W_HW5':w+h5,'legacy_HW6_mixed':h6,'legacy_HW6_diagonal_only':h6diag,'legacy_HW6_offdiagonal':h6-h6diag,'offdiagonal_Z_trilinear_weights_not_amplitudes':offdiag_weights}

def rate_diagnostic(r,b,old,ml):
    D=cx(b['D_LR_re_im']); out={}
    for j,key in ((0,'tau_e'),(1,'tau_mu')):
        o=old[key];A=cx(o['old_full_exact_kernel_amplitude'])
        A+=sum(cx(o[k]) for k in ('paper_fermion','paper_charged_photon','paper_HW4','missing_neutral_charm','missing_charged_charm','missing_charged_tau','missing_diagonal_charged_Z'))-sum(cx(o[k]) for k in ('old_fermion','old_charged_photon','old_HW4'))
        rate=lambda a:float(LN[j]*48*math.pi**3*ALPHA/GF**2*np.sum(abs(a)**2))
        if abs(rate(A)/o['candidate_full_selected_BR']-1)>1e-10:raise ValueError('prior amplitude closure failed')
        v=np.array([D[2,j].conjugate(),D[j,2]])/ml[2]
        delta=(r['projected_kinetic_sum']-r['legacy_W_HW5'])*v
        out[key]={'prior_selected_BR':rate(A),'kinetic_projection_sensitivity_BR':rate(A+delta),'rate_ratio':rate(A+delta)/rate(A),'delta_amplitude':[ser(z) for z in delta]}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();ref=json.loads(a.reference.read_text());prior=json.loads(a.prior.read_text())['cases'];o={'status':'DOUBLET_LIMIT_AND_KINETIC_PROJECTION_DIAGNOSTIC_NOT_CERTIFIED','cases':{}}
    with mp.workdps(55):
        errors=[abs(float(phi(mp.mpf(x)))/new_kernel(x)[0]-1) for x in (1e-6,.01,.1,.25,.5,1.,10.,100.)]
    if max(errors)>1e-12:raise ValueError('Phi convention mismatch')
    o['phi_equal_mass_max_relative']=max(errors)
    for name,b in ref['benchmarks'].items():
        with mp.workdps(55):r=audit(b,ref['v'],ref['m_lep'])
        with mp.workdps(80):r2=audit(b,ref['v'],ref['m_lep'])
        vals=[x['paper'][k] for x in r['unmixed_tests'] for k in x['paper']];vals2=[x['paper'][k] for x in r2['unmixed_tests'] for k in x['paper']]
        r['precision_relative']=float(np.linalg.norm(np.array(vals)-vals2)/max(np.linalg.norm(vals),1e-100));
        if r['precision_relative']>1e-12 or max(x['HW6_relative'] for x in r['unmixed_tests'])>1e-10:raise ValueError('doublet comparison failed')
        r['conditional_rate_diagnostic']=rate_diagnostic(r,b,prior[name],ref['m_lep']);o['cases'][name]=r;print(name,'HW6',[(x['legacy_HW6'],x['paper']['potentialW'],x['HW6_relative']) for x in r['unmixed_tests']],'kinetic',r['projected_kinetic_sum'],r['legacy_W_HW5'],flush=True)
    with a.output.open('x') as f:json.dump(o,f,indent=2)
if __name__=='__main__':main()
