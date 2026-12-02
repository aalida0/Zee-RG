#!/usr/bin/env python3
"""Unequal-mass transverse scalar Zgamma and radial HW6 diagnostics.
No claim of a gauge-complete two-loop Zee calculation.
"""
import argparse,json,math
from pathlib import Path
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from zeerg_barr_zee_audit import ALPHA,SW2,CW2,MW,MZ,GF,LN,lr,new_kernel,old_HW56,cx,ser


def radial(z,y):
    # int_0^infty dt t/[(t+1)(t+y)(t+z)]. Positive for positive masses.
    if min(z,y)<=0:raise ValueError('positive mass ratios required')
    if abs(y-1)<1e-5:
        with mp.workdps(45):
            zz,yy=mp.mpf(z),mp.mpf(y)
            if yy==1:
                if zz==1:return .5
                return float((zz*mp.log(zz)-zz+1)/(zz-1)**2)
            def L(a,b):return 1/a if a==b else mp.log(a/b)/(a-b)
            return float((L(zz,1)-yy*L(zz,yy))/(1-yy))
    return (lr(z,1.)-y*lr(z,y))/(1-y)


def radial_direct(z,y):
    # independent positive radial integral after t=s/(1-s)
    return quad(lambda s:s/((s+1*(1-s))*(s+y*(1-s))*(s+z*(1-s))),0,1,epsabs=1e-13,epsrel=1e-10,limit=250)[0]


def f10_mixed(a,b,y,direct=False):
    # a,b=m_a,b^2/m_phi^2; y=m_Z^2/m_phi^2.
    # Soft-photon triangle coefficient: two photon placements on scalar
    # lines of mass a or b give weights x(1-x)^2 and x^2(1-x).
    # Sum = x(1-x). The outer radial integral fixes the sign by f10.
    fun=radial_direct if direct else radial
    return -quad(lambda x:fun(((1-x)*a+x*b)/(x*(1-x)),y),0,1,epsabs=1e-12,epsrel=1e-11,limit=250)[0]


def soft_pv_check(a,b,t):
    # Independent check of the inner transverse kernel against Eq D.20 of
    # arXiv:2106.08332 (EPJC81 (2021)1148), continued to Euclidean momenta.
    # s_Z=-t, s_phi=-t+d; use B0 finite difference and both C0 orientations.
    # Scale masses to avoid arbitrary dimensions; result in scaled units.
    with mp.workdps(55):
        a,b,t=map(mp.mpf,(a,b,t));scale=max(a,b,t);a,b,t=a/scale,b/scale,t/scale
        w=lambda x:x*(1-x)
        D=lambda x,u,v:(1-x)*u+x*v+t*w(x)
        exact=-mp.quad(lambda x:w(x)/D(x,a,b),[0,.5,1])/2
        errors=[]
        for d in [mp.mpf('1e-5'),mp.mpf('1e-8')]:
            # B0(s_phi)-B0(s_Z) = -int log(1-d*w/D).
            db=-mp.quad(lambda x:mp.log1p(-d*w(x)/D(x,a,b)),[0,.5,1])
            # C0 = - integral simplex 1/(D-d*x*z), integrated over x.
            def C(u,v):return mp.quad(lambda z:mp.log1p(-d*w(z)/D(z,u,v))/(d*z),[0,.5,1])
            pv=(-t*db/d+1+a*C(a,b)+b*C(b,a))/d
            errors.append(float(abs((pv-exact)/exact)))
        return errors


def tri_data(b,v):
    P=np.asarray(b['rotation_charged'])[1:,1:];U=P[:,0];S=P[:,1];m=b['masses'];mk=np.array([m['h1'],m['h2']]);Z=dict(zip(('h','H'),np.asarray(b['rotation_even'])));l=b['quartics'];mu=math.sqrt(2)*U[0]*S[0]*(mk[1]**2-mk[0]**2)/v
    tri={p:P@np.array([[a*l[2]+bb*l[6],-a*mu/(math.sqrt(2)*v)],[-a*mu/(math.sqrt(2)*v),a*l[7]+bb*l[9]]])@P.T for p,(a,bb) in Z.items()}
    return m,mk,Z,U,tri


def kz_matrix(m,mk,Z,U,tri,v):
    gz=np.outer(U,U)/2-SW2*np.eye(2);ve=(-.5+2*SW2)/math.sqrt(SW2*CW2);out={}
    for p,(a,b) in Z.items():
        mass2=m[p]**2; ratios=mk**2/mass2;y=MZ**2/mass2
        common=-ALPHA*v*b/math.sqrt(2)/(128*math.pi**3*mass2)*2*ve/math.sqrt(SW2*CW2)
        out[p]=np.array([[common*tri[p][i,j]*gz[j,i]*f10_mixed(ratios[i],ratios[j],y) for j in range(2)] for i in range(2)])
    return out


def hw6_radial(m,mk,Z,U,tri,v):
    # Exact alternative representation of legacy HW6 difference quotient.
    # Does not validate the derivation of the mixed scalar diagrams.
    pref=ALPHA/(128*math.sqrt(2)*math.pi**3*SW2);out={}
    for p,(a,b) in Z.items():
        mat=np.zeros((2,2))
        for i,k in enumerate(mk):
            for j,l in enumerate(mk):
                def f(x):
                    y=MW**2/k**2;z=(l*l*x+m[p]**2*(1-x))/(k*k*x*(1-x))
                    return x*radial(z,y)/k**2
                # x^2(1-x)/w = x. The two negatives cancel.
                mat[i,j]=pref*v*b*U[i]*tri[p][i,j]*U[j]*quad(f,0,1,epsabs=1e-15,epsrel=1e-11)[0]
        out[p]=mat
    return out


def sums(d):return sum(float(np.sum(x)) for x in d.values())
def diag(d):return sum(float(np.trace(x)) for x in d.values())
def rel(a,b):return abs(a-b)/max(abs(a),abs(b),1e-300)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--prior',type=Path,required=True);p.add_argument('--bosonic',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    r=json.loads(a.reference.read_text());prior=json.loads(a.prior.read_text())['cases'];bos=json.loads(a.bosonic.read_text())['cases'];o={'status':'TRANSVERSE_MIXED_Z_AND_HW6_KERNEL_DIAGNOSTIC_NOT_GAUGE_COMPLETE','cases':{}}
    tests=[]
    for x,y in [(0.01,.2),(.25,.5),(1.,1.),(3.,.999999999),(10.,2.),(70.,.05)]:
        z=f10_mixed(x,x,y);ref=(new_kernel(x/y)[2]-new_kernel(x)[2])/(1-y) if y!=1 and abs(y-1)>1e-6 else f10_mixed(x,x,y,True)
        tests.append(rel(z,ref))
    for x,z,y in [(.2,3.,.4),(4.,.05,2.),(1.,2.,1.),(2.,2.00001,.7)]:
        tests.extend([rel(f10_mixed(x,z,y),f10_mixed(z,x,y)),rel(f10_mixed(x,z,y),f10_mixed(x,z,y,True))])
    o['kernel_max_relative']=max(tests);assert max(tests)<1e-8,tests
    for name,b in r['benchmarks'].items():
        v=r['v'];ml=r['m_lep'];m,mk,Z,U,tri=tri_data(b,v);k=kz_matrix(m,mk,Z,U,tri,v);w=hw6_radial(m,mk,Z,U,tri,v);_,old=old_HW56(m,Z,tri,U,mk,v)
        off=sums(k)-diag(k);offw=sums(w)-diag(w)
        pv=[soft_pv_check(mk[i]**2,mk[j]**2,t) for i,j in [(0,0),(0,1),(1,1)] for t in (0.,m['H']**2)]
        assert max(x[1] for x in pv)<1e-7,pv
        assert rel(sums(w),old)<1e-8,(sums(w),old)
        rev={p:T[::-1,::-1] for p,T in tri.items()};sign=np.array([1.,-1.]);sg={p:T*np.outer(sign,sign) for p,T in tri.items()}
        tests=[rel(sums(k),sums(kz_matrix(m,mk[::-1],Z,U[::-1],rev,v))),rel(sums(k),sums(kz_matrix(m,mk,Z,U*sign,sg,v))),rel(sums(w),sums(hw6_radial(m,mk[::-1],Z,U[::-1],rev,v))),rel(sums(w),sums(hw6_radial(m,mk,Z,U*sign,sg,v)))]
        # Degenerate mass kernel must be invariant under arbitrary orthogonal basis rotation.
        theta=.83;R=np.array([[math.cos(theta),math.sin(theta)],[-math.sin(theta),math.cos(theta)]]);deg=np.repeat(mk[0],2);rt={p:R@T@R.T for p,T in tri.items()}
        tests.extend([rel(sums(kz_matrix(m,deg,Z,U,tri,v)),sums(kz_matrix(m,deg,Z,R@U,rt,v))),rel(sums(hw6_radial(m,deg,Z,U,tri,v)),sums(hw6_radial(m,deg,Z,R@U,rt,v)))])
        assert max(tests)<1e-8,tests
        D=cx(b['D_LR_re_im']);rate={}
        for j,key in ((0,'tau_e'),(1,'tau_mu')):
            q=prior[name][key];A=cx(q['old_full_exact_kernel_amplitude'])+sum(cx(q[x]) for x in ('paper_fermion','paper_charged_photon','paper_HW4','missing_neutral_charm','missing_charged_charm','missing_charged_tau','missing_diagonal_charged_Z'))-sum(cx(q[x]) for x in ('old_fermion','old_charged_photon','old_HW4'))
            vec=np.array([D[2,j].conjugate(),D[j,2]])/ml[2];dz=diag(k)*vec
            assert np.linalg.norm(dz-cx(q['missing_diagonal_charged_Z']))/max(np.linalg.norm(dz),1e-300)<1e-8
            R=lambda aa:float(LN[j]*48*math.pi**3*ALPHA/GF**2*np.sum(abs(aa)**2))
            Akin=A+cx(bos[name]['conditional_rate_diagnostic'][key]['delta_amplitude']);rate[key]={'prior_selected_BR':R(A),'with_transverse_offdiag_Z_BR':R(A+off*vec),'prior_kinetic_projection_BR':R(Akin),'with_both_candidate_changes_BR':R(Akin+off*vec)}
        o['cases'][name]={'Z_kernel_matrices':{p:T.tolist() for p,T in k.items()},'Z_diagonal':diag(k),'Z_offdiagonal':off,'HW6_radial':sums(w),'HW6_offdiagonal':offw,'HW6_legacy_relative':rel(sums(w),old),'basis_max_relative':max(tests),'soft_PV_max_relative_at_1e_minus_8':max(x[1] for x in pv),'conditional_rates':rate}
        print(name,o['cases'][name],flush=True)
    with a.output.open('x') as f:json.dump(o,f,indent=2)
if __name__=='__main__':main()
