#!/usr/bin/env python3
"""Unified restricted-texture fixed-order LFV evaluation. Not a complete gate.
Exact on-shell dipoles recomputed and checked against independent archive.
All other calculated subsets re-evaluated from the supplied model couplings.
"""
import argparse,json
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from zeerg_operator_sign_audit import g,PL,PR,eta,sigma,spin,panels,bil,mixed
from zeerg_tau3l_tree_audit import tree,CHANNELS,WIDTH,kallen
from zeerg_tau_box_audit import neutral_ordered,charged_normal,add
from zeerg_semileptonic_box_audit import aligned_projection,all_flavours
from zeerg_z_penguin_audit import calc,ward_test,static_interference
from zeerg_barr_zee_audit import audit as bz_audit,cx,ser,ALPHA,GF,SW2,LN
from zeerg_mixed_bosonic_audit import tri_data,kz_matrix,sums,diag
try:
    from scalar_boundary_audit import vertices,trilinears,encode,fixed_boundary
except ImportError:
    from zeerg_scalar_boundary_audit import vertices,trilinears,encode,fixed_boundary

LIMITS={'mu_e_g':1.5e-13,'mu_3e':1e-12,'Cr_Au':7e-13,'tau_mu_g':4.2e-8,'tau_e_g':3.3e-8,'tau_3mu':1.9e-8,'tau_mumue':2.7e-8,'h_tau_mu':1.5e-3,'h_tau_e':2e-3}
UNRESOLVED=('finite scalar-Yukawa and VEV/tadpole matching to archive boundary','longitudinal Z and full gauge consistency','tau non-dipole gauge/Goldstone and crossed/Weyl completeness','tau semileptonic LFV and other omitted channels','complete two-loop Zee matching and higher-order corrections to one-loop flavour structures','consistent QED/LEFT and QCD threshold running')
P=(PL,PR);K=1/(16*np.pi**2);E2=4*np.pi*ALPHA
NUC={'Al':((.0161,.0173),(.0155,.0167),.0362,.7054e6),'Au':((.0974,.146),(.0614,.0918),.189,13.07e6),'Ti':((.0396,.0468),(.0368,.0435),.0864,2.59e6)}

def inputs(b,v,ml):
    D=cx(b['D_LR_re_im']);F=np.asarray(b['Fzee_2f'],complex);Z=np.asarray(b['rotation_even']);Pmat=np.asarray(b['rotation_charged']);A=np.eye(2);ms=b['masses'];Y=np.diag(np.sqrt(2)*ml/v).astype(complex)
    if max(abs(D[0,1]),abs(D[1,0]),abs(F[0,1]),np.max(abs(F.imag)))>1e-14:raise ValueError('restricted real-F texture only')
    if not np.allclose(F,-F.T,atol=1e-14,rtol=0):raise ValueError('F antisymmetry')
    for R in (Z,Pmat):
        if not np.allclose(R@R.T,np.eye(len(R)),atol=1e-12,rtol=0):raise ValueError('rotation not orthogonal')
    if not np.allclose(Pmat[0],[1,0,0],atol=1e-12,rtol=0):raise ValueError('Goldstone convention')
    vv=vertices(Y,D,F,Z,A,Pmat);hh,ah=trilinears(b['quartics'],v,Z,A);vv.update(cplhhhhhh=hh.astype(complex),cplAhAhhh=ah.astype(complex))
    data=dict(Ye=Y.conj().T,Ye2W=D.conj().T,Fzee=F,ZH=Z,ZA=A,ZP=Pmat,v1=[v],MFe=ml,MFv=[0.,0.,0.],Mhh=[ms['h'],ms['H']],MAh=[91.1876,ms['A']],MHm=[80.379,ms['h1'],ms['h2']],**vv)
    data={k:np.asarray(x).ravel(order='F') for k,x in data.items()}
    L=np.array([(x[0]*Y+x[1]*D)/np.sqrt(2) for x in Z]+[1j*D/np.sqrt(2)])
    return D,F,Z,Pmat,L,data

def exact_dipoles(b,v,ml):
    """Independent on-shell projection from native_dipole_comparison.py."""
    sigs=[np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1])]; z=np.zeros((2,2)); g0=np.diag([1,1,-1,-1]); gam=[g0]+[np.block([[z,s],[-s,z]]) for s in sigs]; g5=np.block([[z,np.eye(2)],[np.eye(2),z]]); PL=(np.eye(4)-g5)/2; PR=(np.eye(4)+g5)/2; E=np.eye(4)
    def slash(p):return sum(gam[i]*p[i]*(1 if i==0 else -1) for i in range(4))
    def spin(p,m,i):return (slash(p)+m*E)[:,i]/np.sqrt(p[0]+m)
    def fit(N,p,pp,q,mI,mJ):
     A=[]; b=[]
     for j in range(2):
      for i in range(2):
       uj=spin(pp,mJ,j).conj()@g0; ui=spin(p,mI,i)
       for mu in range(4):
        b.append(uj@N[mu]@ui); A.append([uj@gam[mu]@PL@ui,uj@gam[mu]@PR@ui,(p+pp)[mu]*(uj@PL@ui),(p+pp)[mu]*(uj@PR@ui),q[mu]*(uj@PL@ui),q[mu]*(uj@PR@ui)])
     A=np.array(A); b=np.array(b); x=np.linalg.lstsq(A,b,rcond=None)[0]; return -x[2:4]/mI,np.linalg.norm(A@x-b)/max(np.linalg.norm(b),1e-300)
    # composite quadrature
    nodes,weights=np.polynomial.legendre.leggauss(16); edges=np.unique(np.r_[0,10.**np.arange(-16.,0),.5,1-10.**np.arange(-16.,0),1]); X=np.concatenate([(b+a)/2+(b-a)*nodes/2 for a,b in zip(edges[:-1],edges[1:])]); W=np.concatenate([(b-a)*weights/2 for a,b in zip(edges[:-1],edges[1:])]); x3=np.repeat(X,len(X)); x2=np.tile(X,len(X))*(1-x3); w=np.repeat(W,len(X))*np.tile(W,len(X))*(1-x3); mon=lambda x,y:np.array([np.ones_like(x),x,y,x*y,x*x,y*y]); mons=mon(x2,x3); pts=[(0.,0.),(1.,0.),(0.,1.),(1.,1.),(2.,0.),(0.,2.)]; inv=np.linalg.inv(np.array([mon(x,y) for x,y in pts]));
    def project(m,I,J,ms,L=None,a=None,b=None):
     mI,mJ=m[I],m[J]; p=np.array([mI,0.,0.,0.]); omega=(mI*mI-mJ*mJ)/(2*mI); pp=p-np.array([omega,0,0,omega]); q=pp-p; N=np.zeros((4,4,4),complex)
     for k in range(3):
      if L is not None:
       mk=m[k]; gj=L[J,k]*PR+L[k,J].conjugate()*PL; gi=L[k,I]*PR+L[I,k].conjugate()*PL
       den=(1-x3)*mk**2+x3*ms**2-(0 if False else (1-x2-x3)*x3*mI*mI+x2*x3*mJ*mJ)
       def num(mu,x,y):
        r=y*p-x*q; rp=r+q; return gj@(slash(rp)+mk*E)@gam[mu]@(slash(r)+mk*E)@gi
      else:
       gi=a[k,I]*PR+b[k,I]*PL; gj=a[k,J].conjugate()*PL+b[k,J].conjugate()*PR
       den=(x2+x3)*ms**2-(0 if False else (1-x2-x3)*(x2*mI*mI+x3*mJ*mJ))
       def num(mu,x,y):return gj@slash(x*p+y*pp)@gi*((1-2*x)*p[mu]+(1-2*y)*pp[mu])
      if not np.any(gi) or not np.any(gj):continue
      ints=np.sum(mons*(w/den),axis=1)
      for mu in range(4):N[mu]+=np.tensordot(ints@inv,np.array([num(mu,x,y) for x,y in pts]),axes=1)/(16*np.pi**2)
     return fit(N,p,pp,q,mI,mJ)
    D,F,Z,P,L,data=inputs(b,v,ml)
    U,S=P[1:,1],P[1:,2];m=b['masses'];out={}
    for i,j in ((1,0),(2,0),(2,1)):
        terms=[project(ml,i,j,m[k],L=y) for k,y in zip(('h','H','A'),L)]
        terms += [project(ml,i,j,m[k],a=u*D,b=s*F) for k,u,s in zip(('h1','h2'),U,S)]
        if max(x[1] for x in terms)>1e-9:raise ValueError('dipole projection failed')
        out[i,j]=sum(x[0] for x in terms)
    return out

def penguin(D,F,Z,Pmat,L,m,ml,Q):
    U,S=Pmat[1:,1],Pmat[1:,2];mc=[m['h1'],m['h2']];mn=[m[p] for p in ('h','H','A')]
    gS=np.zeros((3,3),complex);gS[2,:2]=.5j*Z[:,1];gS[:2,2]=gS[2,:2].conj();gC=SW2*np.eye(2)-.5*np.outer(U,U)
    C=np.array([[s*F for s in S],[u*D for u in U]])
    zn,zc,un,uc=calc(L,mn,gS,ml,C,mc,gC,SW2-.5,SW2,(-.5,.5),Q*Q)
    if np.linalg.norm(un)+np.linalg.norm(uc)>1e-13:raise ValueError('Z pole weights')
    a=np.zeros(2,complex)
    for M,Lp in zip(mn,L):
        for k,mk in enumerate(ml):
            q=np.array([Lp[0,k]*Lp[1,k].conjugate(),Lp[k,0].conjugate()*Lp[k,1]])
            if not np.any(q):continue
            f=lambda x:x**3*(1/(x*mk**2+(1-x)*M**2)+mk**2/(2*(x*mk**2+(1-x)*M**2)**2))
            a-=K*q*quad(f,0,1,epsabs=1e-16,epsrel=1e-11,limit=250)[0]/3
    for k,M in enumerate(mc):a-=K*np.array([S[k]**2*(F.conj().T@F)[0,1],U[k]**2*(D.conj().T@D)[0,1]])/(18*M**2)
    return a,zn+zc

def vector_penguin(a,z,q,t3):
    return E2*q*a[:,None]-4*np.sqrt(2)*GF*z[:,None]*np.array([t3-q*SW2,-q*SW2])[None,:]
def contact(data,I,J,B,C):return add(*neutral_ordered(data,I,J,B,C),charged_normal(data,I,J,B,C))
def sv(c):return np.array([[c['S'+X+Y] for Y in 'LR'] for X in 'LR']),np.array([[c['V'+X+Y] for Y in 'LR'] for X in 'LR'])

def three_body(ml,I,ch,C,V,Cx,Vx,A,Ax,n=8):
    """Coherent contact and dipole phase space; explicit ordered exchange."""
    M=ml[I];m=np.asarray(ml)[list(ch)]/M;a,b,c=m;G=np.zeros((2,2),complex)
    def direct(p1,p2,p3,m,C,V,A):
        pm=np.zeros_like(p1);pm[:,0]=1;u=spin(pm,1.)[0];ua=spin(p1,m[0])[0].conj()@g[0];ub=spin(p2,m[1])[0].conj()@g[0];v=spin(p3,m[2])[1]
        T=np.zeros((2,len(p1),2,2,2,2),complex)
        for X in range(2):
            for Y in range(2):
                if C[X,Y]:T[0]+=C[X,Y]*np.einsum('nas,nbt->nsabt',bil(ua,P[X],u),bil(ub,P[Y],v))
                if V[X,Y]:
                    for mu in range(4):T[0]+=V[X,Y]*np.einsum('nas,nbt->nsabt',bil(ua,g[mu]@P[X],u),bil(ub,eta[mu]*g[mu]@P[Y],v))
        if np.any(A):
            q=-(p2+p3);q2=np.sum(q*q*eta,axis=1);chir=A[0]*PL+A[1]*PR
            for mu in range(4):
                D=1j*np.einsum('nb,bij->nij',q*eta,sigma[mu])@chir
                T[1]+=E2*np.einsum('nas,nbt->nsabt',bil(ua,D,u),bil(ub,eta[mu]*g[mu],v)/q2[:,None,None])
        return T
    xs,ws=panels((b+c)**2,(1-a)**2,n)
    for x,w in zip(xs,ws):
        E1=(1-a*a-x)/(2*np.sqrt(x));E3=(x+c*c-b*b)/(2*np.sqrt(x));k1=np.sqrt(max(0,kallen(1,a*a,x)))/(2*np.sqrt(x));k3=np.sqrt(max(0,kallen(x,b*b,c*c)))/(2*np.sqrt(x));lo=a*a+c*c+2*(E1*E3-k1*k3);hi=a*a+c*c+2*(E1*E3+k1*k3)
        ys,wy=panels(lo,hi,n);s12=1+sum(m*m)-x-ys;e1=(1+a*a-x)/2+0*ys;e2=(1+b*b-ys)/2;e3=(1+c*c-s12)/2;pz=np.sqrt(np.maximum(0,e1*e1-a*a));pn=np.sqrt(np.maximum(0,e2*e2-b*b));co=np.clip((2*e1*e2-s12+a*a+b*b)/(2*pz*pn),-1,1);sn=np.sqrt(1-co*co)
        p1=np.stack([e1,0*ys,0*ys,pz],1);p2=np.stack([e2,pn*sn,0*ys,pn*co],1);p3=np.stack([e3,-pn*sn,0*ys,-pz-pn*co],1)
        T=(direct(p1,p2,p3,m,C,V,A)-direct(p2,p1,p3,m[[1,0,2]],Cx,Vx,Ax).transpose(0,1,2,4,3,5)).reshape(2,len(ys),16)
        G+=w*np.einsum('n,knx,lnx->kl',wy,T,T.conj())
    width=WIDTH if I==2 else GF**2*M**5/(192*np.pi**3)
    G=G.real*M**5/((2*np.pi)**3*32)/2/(2 if ch[0]==ch[1] else 1)/width
    return {'contact':float(G[0,0]),'dipole':float(G[1,1]),'interference':float(2*G[0,1]),'total':float(G.sum())}

def quark_data(data,b,sm):
    dd={k:x.copy() for k,x in data.items()};dd['MFu']=np.array(sm['up_masses']);dd['MFd']=np.array(sm['down_masses']);dd['g2']=np.array([sm['g2']]);ckm=cx(sm['CKM_re_im']);dd['cplcFuFdcVWmL']=(-sm['g2']/np.sqrt(2)*ckm).ravel(order='F')
    return aligned_projection(dd,b['tb'])

def conversion(CQ,CSq,A,ml,sm):
    mq=dict(zip('uct',sm['up_masses']))|dict(zip('dsb',sm['down_masses']));csn=np.zeros((2,2),complex)
    for i,N in enumerate('pn'):
        f=sm['fT'][N];fg=1-sum(f.values());assert fg>=0 and min(f.values())>=0
        csn[:,i]=sm['mN'][N]*(sum(CSq[q]*f[q]/mq[q] for q in 'uds')+2/27*fg*sum(CSq[q]/mq[q] for q in 'cbt'))
    out={}
    for name,(V,S,D,cap) in NUC.items():
        u,d=CQ['u'].mean(1),CQ['d'].mean(1);vec=-np.sqrt(2)/GF*((2*u+d)*V[0]+(u+2*d)*V[1]);sca=-np.sqrt(2)/GF*(csn[::-1]@S);dip=np.sqrt(E2)/(4*np.sqrt(2)*GF)*A[::-1]*D;pref=2*GF**2*ml[1]**5/(cap*6.582119569e-25);p=np.array([dip,vec,sca]);G=pref*(p@p.conj().T).real
        out[name]={'total':float(G.sum()),'isolated':dict(zip(('dipole','vector','scalar'),map(float,np.diag(G)))),'interference':{'dipole_vector':float(2*G[0,1]),'dipole_scalar':float(2*G[0,2]),'vector_scalar':float(2*G[1,2])}}
    return out

def evaluate(b,v,ml,sm,A=None,n=8):
    exact=exact_dipoles(b,v,ml)
    if A is not None and np.linalg.norm(exact[1,0]-A)/max(np.linalg.norm(A),1e-300)>1e-6:raise ValueError("archived exact dipole mismatch")
    A=exact[1,0]
    D,F,Z,Pmat,L,data=inputs(b,v,ml);m=b['masses'];U,S=Pmat[1:,1],Pmat[1:,2];mn=[m[p] for p in ('h','H','A')];mc=[m['h1'],m['h2']];Q=min(m[p] for p in ('H','A','h1'))
    a,z=penguin(D,F,Z,Pmat,L,m,ml,Q);scalar=fixed_boundary(encode(data),Q,b['tb']);Cscalar=cx(scalar['physical_scalar_direct_4l']);ratio=cx(scalar['Cq_over_mq_LR']);C,V=sv(contact(data,1,0,0,0));V+=vector_penguin(a,z,-1.,-.5)
    _,extra=mixed(F,D,U,S,mc);V[1,0]+=extra[0];V[0,1]+=extra[1];C+=Cscalar
    mu3=three_body(ml,1,(0,0,0),C,V,C,V,A,A,n)
    qb=all_flavours(quark_data(data,b,sm));CQ={};CSq={};mq=dict(zip('uct',sm['up_masses']))|dict(zip('dsb',sm['down_masses']))
    for q,row in qb.items():
        cs,cv=sv(row);up=q in 'uct';CQ[q]=cv+vector_penguin(a,z,2/3 if up else -1/3,.5 if up else -.5);CSq[q]=cs.mean(1)+ratio*mq[q]
    conv=conversion(CQ,CSq,A,ml,sm)
    bz=bz_audit(b,v,ml);mm,mc2,ZZ,UU,tri=tri_data(b,v);kz=kz_matrix(mm,mc2,ZZ,UU,tri,v);off=sums(kz)-diag(kz);tau={};amps={}
    for j,key in ((0,'tau_e'),(1,'tau_mu')):
        r=bz[key];amp=sum(cx(r[k]) for k in ('paper_fermion','paper_charged_photon','old_HW4','missing_neutral_charm','missing_charged_charm','missing_charged_tau','missing_diagonal_charged_Z','unchanged_W','unchanged_HW56'))+exact[2,j]
        amp+=off*np.array([D[2,j].conjugate(),D[j,2]])/ml[2];amps[j]=amp
        tau[key+'_g']=float(LN[j]*48*np.pi**3*ALPHA/GF**2*np.sum(abs(amp)**2))
    tau3={}
    for key,ch in CHANNELS.items():
        i,j,k=ch;C,V=sv(contact(data,2,i,j,k));Cx,Vx=sv(contact(data,2,j,i,k));C+=tree(L,mn,i,j,k);Cx+=tree(L,mn,j,i,k);AA=amps[i] if j==k else np.zeros(2);AX=amps[j] if i==k else np.zeros(2)
        tau3[key]=three_body(ml,2,ch,C,V,Cx,Vx,AA,AX,n)
    mu=float(48*np.pi**3*ALPHA/GF**2*np.sum(abs(A)**2));obs={'mu_e_g':mu,'mu_3e':mu3['total'],'Cr_Au':conv['Au']['total'],'Cr_Al':conv['Al']['total'],'tau_3mu':tau3['mumumu']['total'],'tau_mumue':tau3['emumu']['total'],**tau}
    return {'overall':'UNRESOLVED','omitted':list(UNRESOLVED),'mu_e_gamma_amplitude':[ser(x) for x in A],'tau_gamma_amplitudes':{str(k):[ser(x) for x in aa] for k,aa in amps.items()},'mu3e':mu3,'conversion':conv,'tau_three_body':tau3,'scalar_boundary_Q':Q,'scalar_only_ceiling':scalar['conditional_scalar_only_conversion_ceiling'],'observables':obs,'screen':screen(obs)}

def screen(obs):
    return {k:{'value':obs.get(k),'limit':lim,'status':('NOT_EVALUATED' if k not in obs else 'BELOW_LIMIT_INCLUDED' if np.isfinite(obs[k]) and 0<=obs[k]<=lim else 'FAIL_INCLUDED')} for k,lim in LIMITS.items()}

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--archive',type=Path,required=True);p.add_argument('--sm',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--n',type=int,default=8);p.add_argument('--benchmark');a=p.parse_args();ref=json.loads(a.reference.read_text());sm=json.loads(a.sm.read_text());archive=json.loads(a.archive.read_text())['benchmarks'];out={'status':'UNRESOLVED_FIXED_ORDER_SUBSET','sm':sm,'ward_test':ward_test(),'static_sign_test':static_interference(),'cases':{}}
    for key,b in ref['benchmarks'].items():
        if a.benchmark and key!=a.benchmark:continue
        arc=archive[key.split('_')[0]];assert str(arc['candidate'])==str(b['cand']);e=arc['exact_one_loop_mu_e_gamma'];A=np.array([cx(e['AL']),cx(e['AR'])]);row=evaluate(b,ref['v'],np.array(ref['m_lep']),sm,A,a.n);assert np.isclose(row['observables']['mu_e_g'],e['rate'],rtol=2e-6,atol=0);row['archived_dipole_relative']=float(np.linalg.norm(cx(row['mu_e_gamma_amplitude'])-A)/np.linalg.norm(A));out['cases'][key]=row;print(key,row['observables'],flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
