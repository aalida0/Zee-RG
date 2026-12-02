#!/usr/bin/env python3
"""Independent physical-scalar Z matching for texture-zero mu-e, zero momentum.
Not a gauge-complete LFV gate. All coefficients in L_eff, not native raw signs.
"""
import argparse,json,math
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from zeerg_singlet_native_audit import parse_log,ser
from zeerg_operator_sign_audit import g,PL,PR,eta,sigma,spin
K=1/(16*math.pi**2)
@lru_cache(None)
def F(m2,a,b,Q2):
    # Scalar-current insertion: F= int_0^1 dw w int_0^1 dt log(D/Q^2).
    # Average the log analytically over the scalar mass interpolation.
    def fun(w):
        u,v=sorted(((1-w)*m2+w*a,(1-w)*m2+w*b))
        r=(v-u)/u
        av=math.log(u/Q2)+(r/2-r*r/6+r**3/12 if r<1e-5 else (1+1/r)*math.log1p(r)-1)
        return w*av
    if m2==0:
        return .5*quad(lambda t:math.log(((1-t)*a+t*b)/Q2),0,1,epsabs=1e-13,epsrel=1e-12)[0]-.25
    return quad(fun,0,1,epsabs=1e-12,epsrel=1e-12)[0]
@lru_cache(None)
def Fm(m2,a):
    if m2==0:return 0.
    r=m2/a;u=r-1
    if abs(u)<1e-4:return -r*(.5-u/3+u*u/4-u**3/5)
    return -r*(u-math.log(r))/(u*u)
def calc(neutral, masses, gS, ml, charged, mc, gC, gl, gr, gn, Q2, J=0,I=1):
    """neutral=-physical stripped right vertex; charged=[b_L,a_R] with
    matrices [nu,lepton]. gn=(g_nu for L,R external chirality).
    Returns physical z_L,z_R with vertex -i*g_Z*z_X gamma P_X.
    """
    # UV weights below replace every F by 1; actual pole factor is common.
    zN=np.zeros(2,complex);zC=zN.copy();uvN=zN.copy();uvC=zN.copy()
    m2=np.asarray(masses)**2; c2=np.asarray(mc)**2
    for x in range(2):
        gext=(gl,gr)[x];gopp=(gr,gl)[x]
        # outgoing and incoming couplings in the neutral loop
        Y=neutral if x==0 else neutral.conj().transpose(0,2,1)
        for n,m in enumerate(ml):
            for k,a in enumerate(m2):
                p=Y[k,J,n]*Y[k,I,n].conj()
                zN[x]-=K*p*(gopp-gext)*(F(m*m,a,a,Q2)-Fm(m*m,a))
                uvN[x]-=K*p*(gopp-gext)
                for l,b in enumerate(m2):
                    p=Y[k,J,n]*Y[l,I,n].conj()*gS[k,l]
                    if p:
                        zN[x]-=K*p*F(m*m,a,b,Q2);uvN[x]-=K*p
        C=charged[x]
        for k,a in enumerate(c2):
            p=(C[k].conj().T@C[k])[J,I]*(gn[x]-gext)
            zC[x]-=K*p*F(0.,a,a,Q2);uvC[x]-=K*p
            for l,b in enumerate(c2):
                p=(C[k].conj().T@C[l])[J,I]*gC[k,l]
                zC[x]-=K*p*F(0.,a,b,Q2);uvC[x]-=K*p
    return zN,zC,uvN,uvC

def inputs(d):
    if np.any(d['MFv']):raise ValueError('massless neutrinos required')
    if np.max(abs(d['Fzee'].imag))>1e-14:raise ValueError('native comparison restricted to real F')
    def A(k,n):return d[k].reshape(3,3,n,order='F')
    gz=-2*d['cplFvFvVZL'][0].real; gl=-d['cplcFeFeVZL'][0].real/gz; gr=-d['cplcFeFeVZR'][0].real/gz
    N=-np.stack([A('cplcFeFehhR',2)[:,:,i] for i in range(2)]+[A('cplcFeFeAhR',2)[:,:,1]])
    if np.max(abs(N[:,0,1]))>1e-14 or np.max(abs(N[:,1,0]))>1e-14:raise ValueError('tree mu-e texture violated')
    gS=np.zeros((3,3),complex);gS[2,:2]=-d['cplAhhhVZ'].reshape(2,2,order='F')[1,:]/gz;gS[:2,2]=gS[2,:2].conj()
    # Negative charged scalar vertex, gC = cpl/gz in the production convention.
    gC=d['cplHmcHmVZ'].reshape(3,3,order='F')[1:,1:].real/gz
    C=np.stack([A('cplFvFecHm'+x,3)[:,:,1:].transpose(2,0,1) for x in 'LR'])
    return (N,[*d['Mhh'],d['MAh'][1]],gS,d['MFe'],C,d['MHm'][1:],gC,gl,gr,(-.5,.5)),gz

def ward_test():
    # Fermion-current numerator angular average (d-dimensional), including
    # the finite rational term and m^2 numerator. Leg subtraction uses
    # the equal-mass scalar-current integral. This is a QED Ward test.
    nodes,weights=np.polynomial.legendre.leggauss(48)
    edges=np.unique(np.r_[0.,10.**np.arange(-16,0),.5,1-10.**np.arange(-16,0),1.])
    lo,hi=edges[:-1,None],edges[1:,None];x=(lo+hi)/2+(hi-lo)/2*nodes;w=(hi-lo)/2*weights
    worst=0.
    for r in (0.,1e-14,1e-8,.001,.1,1.,10.,1e4):
        for Q2 in (.25,1.,4.):
            d=x*r+(1-x);d=np.maximum(d,np.finfo(float).tiny)
            # Avoid endpoint rounding with massless internal fermion.
            if r==0:fa=-.25-.5*math.log(Q2)
            else:fa=float(np.sum(w*x*(np.log(d/Q2)+1-r/d)))
            fb=F(r,1.,1.,Q2)
            worst=max(worst,abs(fa-fb))
    if worst>2e-10:raise ValueError(f'Ward kernel discrepancy {worst}')
    return worst

def static_interference():
    # Static target with time component J^0, q=p_e-p_mu, m_mu=1.
    # M_gamma(dipole)=-e^2 Q m_mu/q^2 times the dipole bilinear.
    # At m_e=0 and p_mu at rest it interferes with vector/scalar with
    # the opposite sign for positive target charge in the KKO basis.
    pm=np.array([[1.,0.,0.,0.]]);pe=np.array([[1.,0.,0.,1.]])
    u=spin(pm,1.)[0][0];ub=spin(pe,0.)[0][0].conj()@g[0];q=(pe-pm)[0];q2=np.sum(q*q*eta)
    out={}
    for X,P,Popp in [('L',PL,PR),('R',PR,PL)]:
        V=ub@g[0]@P@u.T;S=ub@Popp@u.T
        dip=ub@(1j*sum(q[b]*eta[b]*sigma[0,b] for b in range(4)))@Popp@u.T
        M=-dip/q2 # e^2 Q=1
        norm=np.linalg.norm(V)
        out[X]={'scalar_vs_vector':float(np.linalg.norm(S-V)/norm),'dipole_plus_vector':float(np.linalg.norm(M+V)/norm)}
        if max(out[X].values())>1e-13:raise ValueError('static interference sign mismatch')
    return out

def archive_calc(ref):
    out={};v=ref['v'];ml=np.asarray(ref['m_lep']);Y=np.diag(np.sqrt(2)*ml/v);sw=.231
    for name,b in ref['benchmarks'].items():
        z=np.asarray(b['D_LR_re_im']);D=z[...,0]+1j*z[...,1];Fz=np.array(b['Fzee_2f']);Z=np.array(b['rotation_even']);P=np.array(b['rotation_charged']);U=P[1:,1];S=P[1:,2];m=b['masses'];N=np.array([ (x[0]*Y+x[1]*D)/np.sqrt(2) for x in Z]+[1j*D/np.sqrt(2)])
        gS=np.zeros((3,3),complex);gS[2,:2]=.5j*Z[:,1];gS[:2,2]=gS[2,:2].conj();gC=sw*np.eye(2)-.5*np.outer(U,U)
        C=np.array([np.array([x*Fz for x in S]),np.array([x*D for x in U])]);Q=min(m[k] for k in ('H','A','h1'))
        args=(N,[m['h'],m['H'],m['A']],gS,ml,C,[m['h1'],m['h2']],gC,sw-.5,sw,(-.5,.5))
        n,c,un,uc=calc(*args,Q*Q);z=n+c;scale=[]
        for f in (.5,2.):
            nn,cc,*_=calc(*args,(f*Q)**2);scale.append(float(np.linalg.norm(nn+cc-z)/max(np.linalg.norm(z),1e-300)))
        out[name]={'z_neutral':[ser(x) for x in n],'z_charged':[ser(x) for x in c],'z_total':[ser(x) for x in z],'uv_norm':float(np.linalg.norm(un)+np.linalg.norm(uc)),'scale_relative':scale}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scale',type=Path,required=True);p.add_argument('--reference',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    out={'status':'RESTRICTED_Z_MATCHING_DIAGNOSTIC','ward_max_absolute_residual':ward_test(),'static_interference':static_interference(),'cases':{}}
    comp=json.loads((a.scale/'scale-comparison.json').read_text())
    for bp,b in comp['cases'].items():
        d=parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');args,gz=inputs(d);Q=b['Q_GeV'];mz=d['MVZ'][0];rows={}
        n,c,un,uc=calc(*args,Q*Q);z=n+c
        print(bp,'neutral',n,'charged',c,'UV',un,uc)
        for q,typ,stem in [('e','Fe','PVO4l'),('u','Fu','PVOlluu'),('d','Fd','PVOlldd')]:
            pred=np.array([[-gz**2/mz**2*(-d['cplc'+typ+typ+'VZ'+Y][0].real/gz)*zx for Y in 'LR'] for zx in z]);raw=np.array([[complex(*b['coefficients'][f'{stem}V{X}{Y}:2,1,1,1']['nominal']) for Y in 'LR'] for X in 'LR']);den=max(np.linalg.norm(raw),np.linalg.norm(pred),1e-300)
            rows[q]={'physical':[[ser(v) for v in x] for x in pred],'native':[[ser(v) for v in x] for x in raw],'opposite_sign_relative':float(np.linalg.norm(pred+raw)/den),'same_sign_relative':float(np.linalg.norm(pred-raw)/den)}
            print(q,rows[q]['opposite_sign_relative'],rows[q]['same_sign_relative'])
            if rows[q]['opposite_sign_relative']>1e-8:raise ValueError('native Z coefficient mismatch')
        scales={}
        for f in (.5,2.):
            nn,cc,*_=calc(*args,(f*Q)**2);scales[str(f)]=float(np.linalg.norm(nn+cc-z)/max(np.linalg.norm(z),1e-300))
        if max(scales.values())>1e-8:raise ValueError('unexpected scalar Z scale dependence')
        out['cases'][bp]={'z_neutral':[ser(x) for x in n],'z_charged':[ser(x) for x in c],'z_total':[ser(x) for x in z],'uv_neutral':[ser(x) for x in un],'uv_charged':[ser(x) for x in uc],'scale_relative':scales,'coefficients':rows}
    if a.reference:out['archive']=archive_calc(json.loads(a.reference.read_text()))
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
