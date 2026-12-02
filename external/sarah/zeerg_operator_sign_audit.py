#!/usr/bin/env python3
"""Restricted sign audit, not a complete LFV gate. Toma-Vicente arXiv:1312.2840 Eq22 and connected massless Weyl box pairings."""
import argparse,json,re,hashlib
from pathlib import Path
import numpy as np
from scipy.integrate import quad
I=np.eye(2);Z=np.zeros((2,2));s=[np.array([[0,1],[1,0]],complex),np.array([[0,-1j],[1j,0]]),np.diag([1.,-1.])];g=[np.diag([1.,1.,-1.,-1.])]+[np.block([[Z,a],[-a,Z]]) for a in s];g5=np.block([[Z,I],[I,Z]]);PL=(np.eye(4)-g5)/2;PR=(np.eye(4)+g5)/2;eta=np.array([1.,-1.,-1.,-1.]);sigma=np.array([[.5j*(a@b-b@a) for b in g] for a in g]);K=1/(16*np.pi**2)
def ser(z):return [float(z.real),float(z.imag)]
def normrel(a,b):return float(np.linalg.norm(a-b)/max(np.linalg.norm(a),np.linalg.norm(b),1e-300))
def panels(a,b,n=8):
 e=np.unique(np.r_[0.,10.**np.arange(-10,0),.5,1-10.**np.arange(-10,0),1.]);x,w=np.polynomial.legendre.leggauss(n);lo,hi=e[:-1,None],e[1:,None];return a+(b-a)*((lo+hi)/2+(hi-lo)/2*x).ravel(),(b-a)*((hi-lo)/2*w).ravel()
def spin(p,m):
 N=np.sqrt(p[:,0]+m);sp=np.einsum('ni,ijk->njk',p[:,1:],s);top=N[:,None,None]*I;low=sp.transpose(0,2,1)/N[:,None,None];return np.concatenate([top,low],axis=2),np.concatenate([low,top],axis=2)
def bil(ub,mat,u):return np.einsum('nsi,nij,ntj->nst',ub,np.broadcast_to(mat,(len(ub),4,4)),u)
def direct(p1,p2,p3,m):
 pm=np.zeros_like(p1);pm[:,0]=1;u1=spin(p1,m)[0].conj()@g[0];u2=spin(p2,m)[0].conj()@g[0];v3=spin(p3,m)[1];ui=spin(pm,1.)[0];q=-(p2+p3);q2=np.sum(q*q*eta,axis=1);t=np.zeros((3,len(q),2,2,2,2),complex)
 for mu in range(4):
  x=bil(u1,g[mu]@PL,ui);y=bil(u2,eta[mu]*g[mu],v3);yl=bil(u2,eta[mu]*g[mu]@PL,v3);t[0]+=np.einsum('nas,nbt->nsabt',x,y);t[2]+=.5*np.einsum('nas,nbt->nsabt',x,yl)
  dip=1j*np.einsum('nb,bij->nij',q*eta,sigma[mu])@PR
  # Existing Zee-RG convention A_R=-A_D from massless charged scalar limit.
  t[1]-=np.einsum('nas,nbt->nsabt',bil(u1,dip,ui),y/q2[:,None,None])
 return t
def gram(m,n=8):
 M=np.zeros((3,3),complex);xs,ws=panels(4*m*m,(1-m)**2,n)
 for x,w in zip(xs,ws):
  E2=np.sqrt(x)/2;E1=(1-x-m*m)/(2*np.sqrt(x));k2=np.sqrt(max(0,E2*E2-m*m));k1=np.sqrt(max(0,E1*E1-m*m));lo=(E1+E2)**2-(k1+k2)**2;hi=(E1+E2)**2-(k1-k2)**2;y,wy=panels(lo,hi,n);s12=1+3*m*m-x-y;e1=(1+m*m-x)/2+0*y;e2=(1+m*m-y)/2;e3=(1+m*m-s12)/2;pz=np.sqrt(np.maximum(0,e1*e1-m*m));pn=np.sqrt(np.maximum(0,e2*e2-m*m));co=np.clip((2*e1*e2-s12+2*m*m)/(2*pz*pn),-1,1);sn=np.sqrt(1-co*co)
  p1=np.stack([e1,0*y,0*y,pz],1);p2=np.stack([e2,pn*sn,0*y,pn*co],1);p3=np.stack([e3,-pn*sn,0*y,-pz-pn*co],1);T=(direct(p1,p2,p3,m)-direct(p2,p1,p3,m).transpose(0,1,2,4,3,5)).reshape(3,len(y),16);M+=w*np.einsum('n,knx,lnx->kl',wy,T,T.conj())
 return M/((2*np.pi)**3*32)/4*(192*np.pi**3)/(3/8)
def fierz_wick():
 L=sum(w*np.einsum('ab,cd->abcd',a@PL,a@PL) for w,a in zip(eta,g));LR=sum(w*np.einsum('ab,cd->abcd',a@PL,a@PR) for w,a in zip(eta,g));E=np.array([[0,1],[-1,0]]);M=[E.T@a@E for a in [I,*s]]
 # A=in L, B=out L, C=out R, D=in R; n at A,C and n-dagger at B,D.
 # AB/CD Wick +, momentum k,-k. AD/BC Wick +, BC reversed minus, momenta k,k.
 normal=-sum(w*np.einsum('ab,cd->abcd',a,a) for w,a in zip(eta,M));extra=-sum(w*np.einsum('ad,cb->abcd',a,a) for w,a in zip(eta,M));r={'LL_Fierz':float(np.max(abs(L+L.transpose(0,3,2,1)))),'LR_Fierz':float(np.max(abs(LR-2*np.einsum('ad,cb->abcd',PR,PL)))),'Weyl_pairing_relative_sign':float(np.max(abs(normal+extra))),'normal_tensor_norm':float(np.linalg.norm(normal))};assert max(r[k] for k in r if k!='normal_tensor_norm')<1e-13;return r
def mixed(F,D,U,S,m):
 G=F.conj().T@F;H=D.conj().T@D;X=F.T@D;a=np.asarray(m)**2;w=np.asarray(U)*S;B=np.array([[quad(lambda x:1/((1-x)*p+x*q),0,1,epsabs=1e-25,epsrel=1e-12)[0] for q in a] for p in a]);c=K/4*(w@B@w);d=K/4*(np.asarray(U)**2@B@np.asarray(S)**2);return np.array([-c*H[0,1]*G[0,0],-c*G[0,1]*H[0,0]]),np.array([d*X[0,1]*X[0,0].conj(),d*X[1,0]*X[0,0].conj()])
def benchmarks(ref):
 out={};rng=np.random.default_rng(92)
 for name,b in ref['benchmarks'].items():
  z=np.array(b['D_LR_re_im']);D=z[...,0]+1j*z[...,1];F=np.array(b['Fzee_2f'],complex);P=np.array(b['rotation_charged']);U=P[1:,1];S=P[1:,2];m=[b['masses']['h1'],b['masses']['h2']];a,c=mixed(F,D,U,S,m);V=np.linalg.qr(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))[0];q,p=mixed(V.conj()@F,V@D,U,S,m);assert normrel(a,q)<1e-12 and normrel(c,p)<1e-12;assert normrel(a,mixed(F,D,U[::-1],S[::-1],m[::-1])[0])<1e-12;assert normrel(c,mixed(F,D,U[::-1],S[::-1],m[::-1])[1])<1e-12;assert np.linalg.norm(mixed(F,D,[1,0],[0,1],m)[0])==0;assert np.linalg.norm(mixed(F,D,[1,0],[0,1],m)[1])>0;out[name]={'normal_RL_LR':[ser(x) for x in a],'candidate_extra_RL_LR':[ser(x) for x in c],'candidate_sum_RL_LR':[ser(x) for x in a+c],'sum_over_normal':(abs(a+c)/abs(a)).tolist()}
 return out
def source_inventory(path):
 text=path.read_text();out={}
 for name in ('Box4L','Box4Lcross'):
  t=re.search(rf'(?ms)^Subroutine Calculate{name}\(.*?^End Subroutine Calculate{name}\b',text).group();out[name]=re.findall(r'(?m)^\s*! ([^\n]*Fv[^\n]*Hm[^\n]*)\nchargefactor[^\n]*\n! Generic diagram: (\w+),\s*InsertionOrder: (\d+)',t)
 return {'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'topologies':out}
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--reference',type=Path,required=True);p.add_argument('--source',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args();r={'status':'RESTRICTED_SIGN_TEST_CANDIDATE_EXTRA_WICK_PAIRING','fierz_wick':fierz_wick(),'benchmarks':benchmarks(json.loads(a.reference.read_text())),'interference':{}}
 if a.source:r['source']=source_inventory(a.source)
 for m in (.00483633,.001):
  G=gram(m);target=np.array([[1.,-2.,1/3],[-2.,16/3*np.log(1/m)-22/3,-2/3],[1/3,-2/3,1/6]]);err=float(np.max(abs((G.real-target)/target)));assert err<.002 and np.max(abs(G.imag))<1e-10;r['interference'][str(m)]={'numerical':G.real.tolist(),'leading_small_mass':target.tolist(),'max_imag':float(np.max(abs(G.imag))),'max_relative':err};print(m,G.real,err,flush=True)
 with a.output.open('x') as f:json.dump(r,f,indent=2)
if __name__=='__main__':main()
