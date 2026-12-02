#!/usr/bin/env python3
"""Additional fixed-order LFV subsets and finite boundary response, not a full gate."""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from zeerg_headline_fixed_order import inputs,penguin,vector_penguin,three_body,sv,contact,NUC,GF,K
from zeerg_tau3l_tree_audit import tree,CHANNELS,WIDTH
from zeerg_z_penguin_audit import calc
from zeerg_barr_zee_audit import cx,ser,SW2,MZ
from zeerg_operator_sign_audit import mixed
Z0=np.zeros((2,2),complex); A0=np.zeros(2,complex)
# HFLAV end-2023 Table 7 combined 90% CL bounds, not a current-limit audit.
LIMITS_P={'pi0':(6.4e-8,8.1e-8),'eta':(7.4e-8,6.1e-8),'etap':(1.3e-7,8.6e-8)}
LIMITS_3={'eee':1.9e-8,'mumumu':1.6e-8,'emumu':2.0e-8,'muee':1.3e-8,'mm_eplus':1.4e-8,'ee_muplus':1.1e-8}
# Celis et al. arXiv:1309.3564 Eqs45-46, Table 4. hq,hs,anomaly in GeV^3.
PARS={'pi0':(.1349768,0.,0.,0.),'eta':(.547862,.001,-.055,.022),'etap':(.95778,.001,.068,.056)}
FPI=.13041

def p_density(name,up,down):
    """Sum y_q <P|m_q i gamma5|0>, LO heavy anomaly; y_c=y_t=up,y_b=down."""
    mass,hq,hs,anom=PARS[name]
    if name=='pi0':return -(up-down)*FPI*mass**2/(2*np.sqrt(2))
    return (up+down)*hq/(2*np.sqrt(2))+down*hs/2-(2*up+down)*anom/2

def two_body(c,M,m,p):
    """Spin-averaged scalar amplitude with exact two-body phase space."""
    if M<=m+p:return 0.
    lam=(M*M-(m+p)**2)*(M*M-(m-p)**2)
    t=(M*M+m*m-p*p)/2*np.vdot(c,c).real+2*M*m*np.real(c[0]*c[1].conjugate())
    return float(np.sqrt(lam)*t/(16*np.pi*M**3*WIDTH))

def pseudoscalars(b,v,ml,D):
    out={}
    for j,key in enumerate(('e','mu')):
        l=1j*np.array([-D[2,j].conjugate(),D[j,2]])/np.sqrt(2)
        for p,(mass,*_) in PARS.items():
            c=l*p_density(p,b['tb'],-b['tb'])/(v*b['masses']['A']**2)
            rate=two_body(c,ml[2],ml[j],mass)
            out[key+'_'+p]={'BR_tree_A_LO_heavy_anomaly':rate,'limit_HFLAV2023':LIMITS_P[p][j],'ratio':rate/LIMITS_P[p][j]}
    return out

def finite_shift(b,v,ml,L,sm,prior):
    """Conditional allowed finite shift delta=(deltaD_mu_e*,deltaD_e_mu)."""
    Z=np.asarray(b['rotation_even']);m=b['masses'];mn=[m[p] for p in ('h','H','A')]
    R=np.array([Z[0,1],Z[1,1],-1j])/np.sqrt(2);T=R.conj()
    ce=np.array([[sum((R if x==0 else T)[k]*(L[k,0,0].conjugate() if y==0 else L[k,0,0])/mn[k]**2 for k in range(3)) for y in range(2)] for x in range(2)])
    cq=sum(Z[k,1]*(Z[k,0]-b['tb']*Z[k,1])/(np.sqrt(2)*v*mn[k]**2) for k in range(2))
    norms=[]
    for x in range(2):
        c=Z0.copy();c[x,:]=ce[x,:]
        norms.append(np.sqrt(three_body(ml,1,(0,0,0),c,Z0,c,Z0,A0,A0,n=4)['total']))
    gain=float(np.linalg.norm(norms));r=prior['observables'];out={'mu3e_sqrtBR_per_unit_delta_norm_ceiling':gain,'mu3e_delta_norm_budget':float((np.sqrt(1e-12)-np.sqrt(r['mu_3e']))/gain),'Cq_over_mq_per_unit_delta':float(cq)}
    V,S,DD,cap=NUC['Au'];pref=2*GF**2*ml[1]**5/(cap*6.582119569e-25)
    gain=np.sqrt(pref)*np.sqrt(2)/GF*max(sm['mN'].values())*abs(cq)*sum(S)
    out['Au_delta_norm_budget']=float((np.sqrt(7e-13)-np.sqrt(r['Cr_Au']))/gain)
    out['Au_sqrtCR_per_unit_delta_norm_ceiling']=float(gain)
    return out

def longitudinal(z,ml):
    """Only longitudinal propagator term from known gamma^mu Z form factor."""
    cv=vector_penguin(A0,z,-1.,-.5);cs=Z0.copy();me,mm=ml[:2]
    for x in range(2):
        for y in range(2):
            l=np.zeros(2);l[1-x]=mm;l[x]=-me;r=np.zeros(2);r[y]=me;r[1-y]=-me
            cs-=cv[x,y]*np.outer(l,r)/MZ**2
    return {'scalar_C_LR':[[ser(z) for z in row] for row in cs], 'max_abs_C_GeV_minus2':float(np.max(abs(cs))), 'isolated_BR':three_body(ml,1,(0,0,0),cs,Z0,cs,Z0,A0,A0,n=4)['total']}

def tau_penguins(D,F,Z,P,L,m,ml,Q,J):
    U,S=P[1:,1],P[1:,2];mc=[m['h1'],m['h2']];mn=[m[p] for p in ('h','H','A')]
    gs=np.zeros((3,3),complex);gs[2,:2]=.5j*Z[:,1];gs[:2,2]=gs[2,:2].conj();gc=SW2*np.eye(2)-.5*np.outer(U,U)
    C=np.array([[s*F for s in S],[u*D for u in U]])
    zn,zc,un,uc=calc(L,mn,gs,ml,C,mc,gc,SW2-.5,SW2,(-.5,.5),Q*Q,J=J,I=2)
    a=np.zeros(2,complex)
    for M,Lp in zip(mn,L):
        for k,mk in enumerate(ml):
            p=np.array([Lp[J,k]*Lp[2,k].conjugate(),Lp[k,J].conjugate()*Lp[k,2]])
            if not np.any(p):continue
            # u=1-x=r*expm1(t) resolves the light-fermion endpoint.
            d=M*M-mk*mk
            if d<=0:raise ValueError('heavy scalar approximation required')
            r=mk*mk/d
            f=lambda t:(1-r*np.expm1(t))**3*(1+.5*np.exp(-t))/d
            a-=K*p*quad(f,0,np.log1p(1/r),epsabs=1e-16,epsrel=1e-11)[0]/3
    for k,M in enumerate(mc):a-=K*np.array([S[k]**2*(F.conj().T@F)[J,2],U[k]**2*(D.conj().T@D)[J,2]])/(18*M**2)
    return a,zn+zc,float(np.linalg.norm(un)+np.linalg.norm(uc))

def extra_weyl(D,F,P,m,I,J,B,C):
    U,S=P[1:,1],P[1:,2];ms=np.array([m['h1'],m['h2']])**2;X=F.T@D
    mat=np.array([[quad(lambda t:1/((1-t)*a+t*b),0,1)[0] for b in ms] for a in ms]);k=K/4*(U**2@mat@S**2);V=Z0.copy()
    V[1,0]=k*X[C,I]*X[B,J].conjugate();V[0,1]=k*X[I,C]*X[J,B].conjugate()
    return V

def tau_subset(b,ml,D,F,Z,P,L,data,prior,Q):
    m=b['masses'];mn=[m[p] for p in ('h','H','A')];pg={j:tau_penguins(D,F,Z,P,L,m,ml,Q,j) for j in (0,1)}
    if max(x[2] for x in pg.values())>1e-12:raise ValueError('physical scalar Z UV weights')
    amp={int(j):cx(a) for j,a in prior['tau_gamma_amplitudes'].items()};out={}
    for key,ch in CHANNELS.items():
        i,j,k=ch
        def pair(a,b):
            C,V=sv(contact(data,2,a,b,k));C+=tree(L,mn,a,b,k);V+=extra_weyl(D,F,P,m,2,a,b,k)
            if b==k:V+=vector_penguin(*pg[a][:2],-1.,-.5)
            return C,V
        C,V=pair(i,j);Cx,Vx=pair(j,i);A=amp[i] if j==k else A0;Ax=amp[j] if i==k else A0
        r=three_body(ml,2,ch,C,V,Cx,Vx,A,Ax,n=6)
        out[key]={'BR_zero_momentum_physical_scalar_subset':r['total'],'prior_BR':prior['tau_three_body'][key]['total'],'limit_HFLAV2023':LIMITS_3[key],'ratio':r['total']/LIMITS_3[key]}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();ref=json.loads(a.reference.read_text());prior=json.loads(a.prior.read_text());v=ref['v'];ml=np.array(ref['m_lep']);out={'status':'PARTIAL_UNRESOLVED','cases':{}}
    assert p_density('pi0',1,1)==0 and p_density('eta',0,0)==0
    assert np.isclose(two_body(np.array([1.,0.]),1.,0.,0.),1/(32*np.pi*WIDTH))
    for name,b in ref['benchmarks'].items():
        D,F,Z,P,L,data=inputs(b,v,ml);m=b['masses'];Q=min(m[p] for p in ('H','A','h1'));pr=prior['cases'][name];az,z=penguin(D,F,Z,P,L,m,ml,Q)
        extra=extra_weyl(D,F,P,m,1,0,0,0);_,x=mixed(F,D,P[1:,1],P[1:,2],[m['h1'],m['h2']]);assert np.allclose([extra[1,0],extra[0,1]],x,rtol=1e-10,atol=1e-45)
        row={'pseudoscalar_tau':pseudoscalars(b,v,ml,D),'finite_boundary_shift':finite_shift(b,v,ml,L,prior['sm'],pr),'known_longitudinal_Z':longitudinal(z,ml),'tau_three_body_diagnostic':tau_subset(b,ml,D,F,Z,P,L,data,pr,Q)}
        out['cases'][name]=row;print(name,json.dumps(row),flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
