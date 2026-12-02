#!/usr/bin/env python3
"""Tau -> three charged leptons: tree and validated one-loop dipole subset.
No claim of complete LFV; all amplitudes are in physical L_eff convention.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from zeerg_operator_sign_audit import g,PL,PR,eta,sigma,spin,bil,panels
from zeerg_singlet_native_audit import parse_log,ser
P=(PL,PR); ALPHA=1/137.035999; WIDTH=6.582119569e-25/290.3e-15
CHANNELS={'eee':(0,0,0),'mumumu':(1,1,1),'emumu':(0,1,1),'muee':(1,0,0),'mm_eplus':(1,1,0),'ee_muplus':(0,0,1)}
def tree(L,m,a,b,c):
    # bar(l_a) tau, bar(l_b) l_c. L=right vertex of -L_int.
    return np.array([[sum((x[a,2] if X else x[2,a].conj())*(x[b,c] if Y else x[c,b].conj())/ms**2 for x,ms in zip(L,m)) for Y in range(2)] for X in range(2)])
def kallen(a,b,c):return (a-b-c)**2-4*b*c
def direct(p1,p2,p3,m,C,A):
    pm=np.zeros_like(p1);pm[:,0]=1
    ua=spin(p1,m[0])[0].conj()@g[0];ub=spin(p2,m[1])[0].conj()@g[0];v=spin(p3,m[2])[1];ui=spin(pm,1.)[0]
    T=np.zeros((2,len(p1),2,2,2,2),complex)
    for X in range(2):
        for Y in range(2):
            if C[X,Y]:T[0]+=C[X,Y]*np.einsum('nas,nbt->nsabt',bil(ua,P[X],ui),bil(ub,P[Y],v))
    if np.any(A):
        q=-(p2+p3);q2=np.sum(q*q*eta,axis=1);ch=A[0]*PL+A[1]*PR
        for mu in range(4):
            D=1j*np.einsum('nb,bij->nij',q*eta,sigma[mu])@ch
            T[1]+=4*np.pi*ALPHA*np.einsum('nas,nbt->nsabt',bil(ua,D,ui),bil(ub,eta[mu]*g[mu],v)/q2[:,None,None])
    return T

def integrate(M,masses,channel,C,Cx,A,Ax,n=8):
    m=np.asarray(masses)[list(channel)]/M; a,b,c=m
    G=np.zeros((2,2),complex);xs,ws=panels((b+c)**2,(1-a)**2,n)
    for x,w in zip(xs,ws):
        E1=(1-a*a-x)/(2*np.sqrt(x)); E3=(x+c*c-b*b)/(2*np.sqrt(x))
        k1=np.sqrt(max(0,kallen(1,a*a,x)))/(2*np.sqrt(x)); k3=np.sqrt(max(0,kallen(x,b*b,c*c)))/(2*np.sqrt(x))
        lo=a*a+c*c+2*(E1*E3-k1*k3);hi=a*a+c*c+2*(E1*E3+k1*k3)
        ys,wy=panels(lo,hi,n);s12=1+sum(m*m)-x-ys
        e1=(1+a*a-x)/2+0*ys;e2=(1+b*b-ys)/2;e3=(1+c*c-s12)/2
        pz=np.sqrt(np.maximum(0,e1*e1-a*a));pn=np.sqrt(np.maximum(0,e2*e2-b*b))
        co=np.clip((2*e1*e2-s12+a*a+b*b)/(2*pz*pn),-1,1);sn=np.sqrt(1-co*co)
        p1=np.stack([e1,0*ys,0*ys,pz],1);p2=np.stack([e2,pn*sn,0*ys,pn*co],1);p3=np.stack([e3,-pn*sn,0*ys,-pz-pn*co],1)
        T=(direct(p1,p2,p3,m,C,A)-direct(p2,p1,p3,m[[1,0,2]],Cx,Ax).transpose(0,1,2,4,3,5)).reshape(2,len(ys),16)
        G+=w*np.einsum('n,knx,lnx->kl',wy,T,T.conj())
    return G*M**5/((2*np.pi)**3*32)/2/(2 if channel[0]==channel[1] else 1)/WIDTH

def read_dipoles(p):
    d=json.loads(p.read_text());return {bp:{int(k[1])-1:sum(np.array(v)[:,0]+1j*np.array(v)[:,1] for v in x['ref'].values()) for k,x in row.items() if k.startswith('3')} for bp,row in d.items()}
def check_inputs(d,log):
    for i in (1,2):
        rows=dict(re.findall(r'ZEERG_DIPOLE_ARG\s+(\w+)\s+3\s+'+str(i)+r'\s+([^\n]+)',log))
        for k in ('MFe','Mhh','MAh','MHm','cplcFeFehhR','cplcFeFehhL','cplcFeFeAhR','cplcFeFeAhL','cplFvFecHmL','cplFvFecHmR'):
            v=rows[k];a=np.array([complex(float(x),float(y)) for x,y in re.findall(r'\(\s*([^,]+),\s*([^\)]+)\)',v)]) if '(' in v else np.array([float(x) for x in v.split()])
            if not np.array_equal(a,d[k]):raise ValueError(f'not matched input {i} {k}')

def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--scale',type=Path,required=True);ap.add_argument('--dipoles',type=Path,required=True);ap.add_argument('--dipole-logs',type=Path,required=True);ap.add_argument('--output',type=Path,required=True);ap.add_argument('--n',type=int,default=8);a=ap.parse_args()
    r=json.loads((a.scale/'scale-comparison.json').read_text());dip=read_dipoles(a.dipoles);out={'status':'TREE_PLUS_ONE_LOOP_DIPOLE_SUBSET_NOT_COMPLETE','tau_width_GeV':WIDTH,'alpha':ALPHA,'input_match':'exact logged masses and vertices','cases':{}}
    for bp,row in r['cases'].items():
        d=parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');check_inputs(d,(a.dipole_logs/bp/'run.log').read_text());L=-np.array([*d['cplcFeFehhR'].reshape(3,3,2,order='F').transpose(2,0,1),d['cplcFeFeAhR'].reshape(3,3,2,order='F')[:,:,1]])
        ms=[*d['Mhh'],d['MAh'][1]];ml=d['MFe'];M=ml[2];out['cases'][bp]={}
        for mode,(i,j,k) in CHANNELS.items():
            C=tree(L,ms,i,j,k);Cx=tree(L,ms,j,i,k);A=dip[bp][i] if j==k else np.zeros(2);Ax=dip[bp][j] if i==k else np.zeros(2)
            # Native indices = (incoming, outgoing, pair antifermion, pair fermion).
            idx=f'3,{i+1},{k+1},{j+1}'
            if i==j: native=np.array([[complex(*row['coefficients'][f'TSO4lS{X}{Y}:{idx}']['nominal']) for Y in 'LR'] for X in 'LR'])
            else:native=np.array([[complex(*row['coefficients'][f'TSO4lS{X}{Y}cross:{idx}']['nominal']) for Y in 'LR'] for X in 'LR'])
            err=float(np.linalg.norm(C-native)/max(np.linalg.norm(C),np.linalg.norm(native),1e-300));assert err<1e-10,(bp,mode,err)
            G=integrate(M,ml,(i,j,k),C,Cx,A,Ax,a.n);b=G.real;rec={'tree_BR':float(b[0,0]),'one_loop_dipole_BR':float(b[1,1]),'interference_BR':float(2*b[0,1]),'subset_BR':float(b.sum()),'tree_native_relative':err,'tree_C':[[ser(z) for z in rr] for rr in C]}
            if j==k:
                # normalisation only: exact physical daughter mass correction for on-shell dipoles.
                rad=ALPHA*M**5/(4*WIDTH)*(1-(ml[i]/M)**2)**3*np.sum(abs(A)**2)
                rec.update(one_loop_radiative_BR=float(rad),dipole_ratio=float(b[1,1]/rad) if rad else None)
            out['cases'][bp][mode]=rec;print(bp,mode,{k:v for k,v in rec.items() if k!='tree_C'},flush=True)
    with a.output.open('x') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
