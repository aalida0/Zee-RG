#!/usr/bin/env python3
"""Selected two-loop Zee dipoles: corrected arXiv:2410.17313v4 comparison.
Not a complete two-loop matching or physics gate. Uses archive tree inputs.
"""
import argparse,json,math
from pathlib import Path
from functools import lru_cache
import numpy as np
import mpmath as mp
from scipy.integrate import quad
from scipy.special import spence
ALPHA=1/137.035999; SW2=.231; CW2=1-SW2; MW=80.379; MZ=91.1876; MT=172.5; MB=4.18; MC=1.27
GF=1.1663788e-5; LN={0:.1782,1:.1739}

def ser(z):return [float(z.real),float(z.imag)]
def cx(z):
    z=np.asarray(z);return z[...,0]+1j*z[...,1]
def rel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-300))
def lr(a,b):
    t=(a-b)/b
    return (1-t/2+t*t/3)/b if abs(t)<1e-6 else math.log(a/b)/(a-b)
@lru_cache(None)
def old_kernel(z):
    def f(fun):return quad(fun,0,1,epsabs=1e-13,epsrel=2e-11,limit=300)[0]
    return (z/2*f(lambda t:(1-2*t*(1-t))*lr(t*(1-t),z)),z/2*f(lambda t:lr(t*(1-t),z)), -.5*f(lambda t:t*(1-t)*lr(t*(1-t),z)))
@lru_cache(None)
def new_kernel(z):
    # Closed dilogarithm form of Phi(1/(4z)), independent of old quadrature.
    # g(z)=z*Phi/2. Handle the removable threshold at z=1/4 by its limit.
    with mp.workdps(55):
        x=mp.mpf(z)
        if x==mp.mpf('.25'):p=8*mp.log(2)
        else:
            y=mp.sqrt(1-4*x)
            p=mp.re(2/y*(mp.polylog(2,1-(1-y)/(2*x))-mp.polylog(2,1-(1+y)/(2*x))))
        f2=(1-2*x)*p+2*(2+mp.log(x));f9=x*p-mp.log(x)-2
        return float(p),float(f2),float(f9)
def dd(f,x,y):
    if abs(x-y)<1e-10*max(x,y):
        raise ValueError('degenerate divided difference not implemented in audit')
    return (x*f(y)-y*f(x))/(x-y)
def new_dd(k,x,y):
    return y/(x-y)*(new_kernel(x)[k]-new_kernel(y)[k])
def old_fermion(L,mass,ferm,j,i,ml):
    r=np.zeros(2,complex)
    for p,Lp in L.items():
        for mf,nc,q,t3,coup in ferm.values():
            S,P=coup[p];x=mf**2/mass[p]**2;y=mf**2/MZ**2
            FH,FA,_=old_kernel(x);zc=(1-4*SW2)*(2*t3-4*q*SW2)/(16*SW2*CW2)
            k=-ALPHA*nc*q/(8*math.pi**3*mf)*(q*(S*FH+1j*P*FA)+zc*(S*dd(lambda a:old_kernel(a)[0],x,y)+1j*P*dd(lambda a:old_kernel(a)[1],x,y)))
            r+=np.array([(Lp[i,j]*k).conjugate(),Lp[j,i]*k])/ml[i]
    return r

def paper_fermion(D,Z,mass,ferm,j,i,ml,v):
    # Eq54/55 in the corrected v4: rho_e^dagger=D/sqrt(2),
    # rho_u=-tb*m/v, rho_d^dagger=-tb*m/v. q_k2=(cba,-sba,i).
    # Eq48 gives A=-c/(8 pi^2 v^2) in the repository convention;
    # this sign is also checked with the one-loop charged-scalar limit.
    r=0j;l=0j;ve=(-.5+2*SW2)/math.sqrt(SW2*CW2)
    for p,(q1,q2) in Z.items():
        for mf,nc,q,t3,coup in ferm.values():
            S,P=coup[p];x=mf**2/mass[p]**2;y=mf**2/MZ**2
            f1,f2,_=new_kernel(x);vf=(t3-2*q*SW2)/math.sqrt(SW2*CW2)
            J1=q*f1+vf*ve/4*new_dd(0,x,y);J2=q*f2+vf*ve/4*new_dd(1,x,y)
            # algebraic reduction of the corrected equations to S,P couplings.
            k=nc*ALPHA*q/(4*math.pi)*mf/ml[i]*v*v/mass[p]**2*2*(S*J2+1j*P*J1)
            r+=D[j,i]/math.sqrt(2)*q2*k;l+=D[i,j].conjugate()/math.sqrt(2)*q2.conjugate()*k.conjugate()
    return -np.array([l,r])/(8*math.pi**2*v*v)

def tf5(x):return 3*x-.5*(13-6*x)*math.log(x)+(2-x)*(2-3*x)*(spence(1/x)-math.pi**2/6)
def tf6(x):return -3*x+.5*(1-6*x)*math.log(x)+x*(2-3*x)*(spence(1/x)-math.pi**2/6)
def old_hw4(mk,tb,v,mb=MB):
    def fn(x):
        y=x*(1-x);a=MT**2*x+mb**2*(1-x)
        g= -lr(a/mk**2,y)+lr(a/MW**2,y)
        return (2/3*x-1/3*(1-x))*(-tb)*(mb**2*y+MT**2*x*(1+x))*g
    val=quad(fn,0,1,epsabs=1e-7,epsrel=2e-11,limit=300)[0]
    return ALPHA/(128*math.sqrt(2)*math.pi**3*SW2)*6/(v*(mk**2-MW**2))*val

def paper_hw_tb(mk,tb,v):
    x=MT**2/mk**2;y=MT**2/MW**2
    f5=y/(x-y)*(tf5(x)-tf5(y));f6=y/(x-y)*(tf6(x)-tf6(y))
    return -ALPHA/(64*math.sqrt(2)*math.pi**3*SW2*mk**2)*(-tb/v)*(MT**2*f5+MB**2*f6)

def paper_hw_charm(mk,tb,v,mc):
    w=MW**2/mk**2
    return -ALPHA/(128*math.sqrt(2)*math.pi**3*SW2*mk**2)*(-tb/v)*mc**2*(13+4*math.log(mc**2/mk**2)+4*math.log(mc**2/MW**2))*math.log(w)/(1-w)

def paper_hw_tau(mk,D33,mtau):
    w=MW**2/mk**2
    # Eq58, rho_l,33=D33* /sqrt2. L amplitude follows conjugation.
    return -ALPHA/(256*math.pi**3*SW2*mk**2)*mtau*D33.conjugate()*math.log(w)/(1-w)

@lru_cache(None)
def old_G(z):
    def h(t):return .5-t/3+t*t/4 if abs(t)<1e-4 else (1-math.log1p(t)/t)/t
    return -.5*quad(lambda x:h(x*(1-x)/z-1),0,1,epsabs=1e-13,epsrel=2e-11,limit=300)[0]

def old_W(mass,Z,v):
    result=0.
    for p,(a,b) in Z.items():
        if p=='A':continue
        x=MW**2/mass[p]**2;y=MW**2/MZ**2;FH,FA,_=old_kernel(x);G=old_G(x);tw=SW2/CW2
        br=3*FH+23/4*FA+3/4*G+(FH-FA)/(2*x)
        br+=(1-4*SW2)/(8*SW2)*((5-tw+(1-tw)/(2*x))*dd(lambda a:old_kernel(a)[0],x,y)+(7-3*tw-(1-tw)/(2*x))*dd(lambda a:old_kernel(a)[1],x,y)+1.5*(FA+G))
        result+=b/math.sqrt(2)*ALPHA/(16*math.pi**3*v)*a*br
    return result

def old_HW56(mass,Z,tri,U,mk,v):
    # Direct quadrature of the existing code's sets 5,6; not independent physics validation.
    r5=r6=0.;pref=ALPHA/(128*math.sqrt(2)*math.pi**3*SW2)
    for k,mk0 in enumerate(mk):
        dm=mk0**2-MW**2
        for p,(a,b) in Z.items():
            if p=='A':continue
            mp2=mass[p]**2
            def diff(x,mj2):
                y=x*(1-x);q=mj2*x+mp2*(1-x)
                return -lr(q/mk0**2,y)+lr(q/MW**2,y)
            r5+=U[k]**2*a*b/(v*dm)*quad(lambda x:x*x*((mk0**2+MW**2-mp2)*(1-x)-4*MW**2)*diff(x,MW**2),0,1,epsabs=1e-8,epsrel=2e-11)[0]
            for j,mj in enumerate(mk):
                r6+=v*b*U[k]*tri[p][k,j]*U[j]/dm*quad(lambda x:x*x*(x-1)*diff(x,mj**2),0,1,epsabs=1e-13,epsrel=2e-11)[0]
    return pref*r5,pref*r6

def old_1loop(L,m,D,F,U,S,mk,ml,j,i):
    # Existing leading mass expansion, no claim of new one-loop validation.
    al=ar=0j
    for p,Y in L.items():
        E1=Y.conj().T@Y;E2=Y@Y.conj().T;W=ml/ml[i]*(np.log(m[p]**2/ml**2)-1.5)
        al+=(np.sum(Y.conj().T[j,:]*Y.conj().T[:,i]*W)+(E1[j,i]+ml[j]/ml[i]*E2[j,i])/6)/(16*math.pi**2*m[p]**2)
        ar+=(np.sum(Y[j,:]*Y[:,i]*W)+(E2[j,i]+ml[j]/ml[i]*E1[j,i])/6)/(16*math.pi**2*m[p]**2)
    KH=np.sum(U*U/mk**2);KF=np.sum(S*S/mk**2);H=(D.conj().T@D)[j,i];G=(F.conj().T@F)[j,i]
    return np.array([al,ar])-np.array([KH*H+ml[j]/ml[i]*KF*G,KF*G+ml[j]/ml[i]*KH*H])/(192*math.pi**2)

def audit(b,v,ml):
    D=cx(b['D_LR_re_im']);Zmat=np.asarray(b['rotation_even']);Pmat=np.asarray(b['rotation_charged']);U=Pmat[1:,1];S=Pmat[1:,2];m=b['masses'];tb=b['tb'];l=b['quartics'];Z={'h':tuple(Zmat[0]),'H':tuple(Zmat[1]),'A':(0.,1j)};L={p:q1*np.diag(ml/v)+q2*D/math.sqrt(2) for p,(q1,q2) in Z.items()};ferm={}
    for name,mf,nc,q,t3 in [('t',MT,3,2/3,.5),('b',MB,3,-1/3,-.5),('tau',ml[2],1,-1.,-.5),('c',MC,3,2/3,.5)]:
        cp={p: ((mf/v*(q1-tb*(q2.conjugate() if t3>0 else q2))) if name!='tau' else L[p][2,2]) for p,(q1,q2) in Z.items()}
        ferm[name]=(mf,nc,q,t3,{p:(z.real,z.imag) for p,z in cp.items()})
    oldf={k:v for k,v in ferm.items() if k!='c'};mk=np.array([m['h1'],m['h2']]);mu=math.sqrt(2)*U[0]*S[0]*(mk[1]**2-mk[0]**2)/v
    tri={p:Pmat[1:,1:]@np.array([[a*l[2]+bb*l[6],-a*mu/(math.sqrt(2)*v)],[-a*mu/(math.sqrt(2)*v),a*l[7]+bb*l[9]]])@Pmat[1:,1:].T for p,(a,bb) in Z.items() if p!='A'}
    def rates(a,j):return float(LN[j]*48*math.pi**3*ALPHA/GF**2*np.sum(abs(a)**2))
    out={}; W=old_W(m,Z,v);H5,H6=old_HW56(m,Z,tri,U,mk,v);F=cx(np.stack([np.asarray(b['Fzee_2f']),np.zeros((3,3))],axis=-1)); hwold=sum(u*u*old_hw4(k,tb,v) for u,k in zip(U,mk));hwnew=sum(u*u*paper_hw_tb(k,tb,v) for u,k in zip(U,mk));hwzero=sum(u*u*old_hw4(k,tb,v,0) for u,k in zip(U,mk));hwnewzero=0.
    for u,k in zip(U,mk):
        x=MT**2/k**2;y=MT**2/MW**2;hwnewzero+=u*u*(-ALPHA/(64*math.sqrt(2)*math.pi**3*SW2*k**2)*(-tb/v)*MT**2*y/(x-y)*(tf5(x)-tf5(y)))
    hc=sum(u*u*paper_hw_charm(k,tb,v,MC) for u,k in zip(U,mk));ht=sum(u*u*paper_hw_tau(k,D[2,2],ml[2]) for u,k in zip(U,mk))
    for j in (0,1):
        i=2;old=old_fermion(L,m,oldf,j,i,ml);new=paper_fermion(D,Z,m,oldf,j,i,ml,v);charm=paper_fermion(D,Z,m,{'c':ferm['c']},j,i,ml,v);c_old=np.zeros(2,complex);c_new=c_old.copy();c_z=c_old.copy();vec=np.array([D[i,j].conjugate(),D[j,i]])/ml[i]
        for p,(q1,q2) in Z.items():
            if p=='A':continue
            for a,k in enumerate(mk):
                x=k*k/m[p]**2;y=MZ*MZ/m[p]**2;oldk=ALPHA*v/(16*math.pi**3*m[p]**2)*tri[p][a,a]*old_kernel(x)[2];newk=-ALPHA*v/(32*math.pi**3*m[p]**2)*tri[p][a,a]*new_kernel(x)[2];c_old+=vec*q2/math.sqrt(2)*oldk;c_new+=vec*q2/math.sqrt(2)*newk
                # Diagonal Z exchange only (not the off-diagonal mixed-scalar Z term).
                zcharge=U[a]**2/2-SW2;ve=(-.5+2*SW2)/math.sqrt(SW2*CW2)
                f10=(math.log(y)-x*new_kernel(x)[0]+x/y*new_kernel(x/y)[0])/(1-y)
                c_z+=vec*q2/math.sqrt(2)*(-ALPHA*v/(128*math.pi**3*m[p]**2)*(2*zcharge/math.sqrt(SW2*CW2))*ve*tri[p][a,a]*f10)
        hwoldA=hwold*vec;hwnewA=hwnew*vec;hcA=hc*vec;htA=vec*np.array([ht.conjugate(),ht]);oldsum=old+c_old+hwoldA;newsum=new+c_new+hwnewA+charm+hcA+htA+c_z
        one=old_1loop(L,m,D,F,U,S,mk,ml,j,i);wA=W*vec;hw56=(H5+H6)*vec;oldfull=oldsum+one+wA+hw56;newfull=newsum+one+wA+hw56
        out['tau_e' if j==0 else 'tau_mu']={'old_full_exact_kernel_BR':rates(oldfull,j),'candidate_full_selected_BR':rates(newfull,j),'candidate_vs_old_full_selected':rates(newfull,j)/rates(oldfull,j),'old_full_exact_kernel_amplitude':[ser(z) for z in oldfull],'unchanged_W':[ser(z) for z in wA],'unchanged_HW56':[ser(z) for z in hw56],'unchanged_one_loop':[ser(z) for z in one],'old_fermion':[ser(z) for z in old],'paper_fermion':[ser(z) for z in new],'fermion_relative':rel(old,new),'old_charged_photon':[ser(z) for z in c_old],'paper_charged_photon':[ser(z) for z in c_new],'charged_photon_relative':rel(c_old,c_new),'old_HW4':[ser(z) for z in hwoldA],'paper_HW4':[ser(z) for z in hwnewA],'HW4_relative':rel(hwoldA,hwnewA),'missing_neutral_charm':[ser(z) for z in charm],'missing_charged_charm':[ser(z) for z in hcA],'missing_charged_tau':[ser(z) for z in htA],'missing_diagonal_charged_Z':[ser(z) for z in c_z],'old_selected_BR':rates(oldsum,j),'candidate_selected_BR':rates(newsum,j),'candidate_vs_old_selected':rates(newsum,j)/rates(oldsum,j)}
    out['HW4_kernel']={'old_finite_mb':hwold,'paper_small_mb':hwnew,'old_mb_zero':hwzero,'paper_mb_zero':hwnewzero,'mb_zero_relative':abs(hwzero-hwnewzero)/max(abs(hwzero),abs(hwnewzero))}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();ref=json.loads(a.reference.read_text());out={'status':'SELECTED_TWO_LOOP_DIAGNOSTIC_NOT_COMPLETE','sources':['arXiv:2410.17313v4 (corrected equations 54-55)','arXiv:1502.04199','JHEP07(2026)184'],'inputs':{'alpha':ALPHA,'SW2':SW2,'MW':MW,'MZ':MZ,'MT':MT,'MB':MB,'MC_diagnostic':MC},'cases':{}}
    for z in [1e-6,.01,.1,.25,.5,1.,10.,100.]:
        o=old_kernel(z);n=new_kernel(z);r=rel(np.array(o),np.array([z/2*n[1],z/2*n[0],-.5*n[2]]));assert r<1e-9,(z,o,n,r)
    for name,b in ref['benchmarks'].items():
        r=audit(b,ref['v'],np.array(ref['m_lep']));assert r['HW4_kernel']['mb_zero_relative']<1e-9;assert max(r[c][k] for c in ('tau_e','tau_mu') for k in ('fermion_relative','charged_photon_relative'))<1e-9;out['cases'][name]=r;print(name,r['HW4_kernel'],{k:{kk:vv for kk,vv in v.items() if 'relative' in kk or 'BR' in kk or 'candidate_vs' in kk} for k,v in r.items() if k.startswith('tau')},flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
