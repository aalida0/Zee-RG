#!/usr/bin/env python3
"""Independent scalar-only mu-e vertex in the native zero-momentum approximation.
Finite MS-like scalar loop functions, external-leg insertions, no gauge certificate.
Standalone diagnostic, not imported by the production solver.
"""
import argparse,json,re
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.integrate import quad

K=1/(16*np.pi**2)
EDGES=np.unique(np.r_[0.,10.**np.arange(-14,0),.5,1-10.**np.arange(-14,0),1.])
def integrate(fn, epsabs):
    return sum(quad(fn,lo,hi,epsabs=epsabs,epsrel=2e-11,limit=100)[0]
               for lo,hi in zip(EDGES[:-1],EDGES[1:]))

@lru_cache(None)
def b_integrals(f2,s2,Q2):
    # iPi = i/(16pi^2) integral [slash k + m] / denominators
    # Feynman shift k -> k+x*p: coefficient of slash p is integral x*(-ln D/Q^2).
    if f2 == 0 and s2 > 0:
        l=np.log(s2/Q2)
        return 1-l,.25-.5*l
    fn=lambda x:-np.log(((1-x)*f2+x*s2)/Q2)
    nodes,weights=np.polynomial.legendre.leggauss(32)
    lo,hi=EDGES[:-1,None],EDGES[1:,None]
    x=(lo+hi)/2+(hi-lo)/2*nodes
    w=(hi-lo)/2*weights
    return tuple(float(np.sum(w*fn(x)*x**j)) for j in (0,1))

@lru_cache(None)
def triangle(a,b,c,Q2):
    # Direct Feynman parameters: denominator D=x*a+y*b+(1-x-y)*c.
    # k^2 numerator: 2*[ -log(D/Q2) - 1/2 ]; mass numerator: -1/D.
    # Integrate y analytically and x numerically, not via a B0/C0 reduction.
    def inner(x,kind):
        n=1-x
        u,v=sorted((x*a+n*c,x*a+n*b))
        r=(v-u)/u
        if r<1e-5:
            avg=np.log(u/Q2)+r/2-r*r/6+r**3/12-r**4/20
            inv=(1-r/2+r*r/3-r**3/4+r**4/5)/u
        else:
            avg=np.log(u/Q2)+(1+1/r)*np.log1p(r)-1
            inv=np.log1p(r)/(r*u)
        return n*(-2*avg-1) if kind==0 else -n*inv
    return tuple(integrate(lambda x:inner(x,k),2e-13 if k==0 else 1e-17)
                 for k in (0,1))

def evaluate(log,Q2):
    d=dict(re.findall(r'ZEERG_SCALE_INPUT\s+(\w+)\s+([^\n]+)',log))
    def c(k,shape):
        return np.array([complex(float(x),float(y)) for x,y in re.findall(
            r'\(\s*([^,]+),\s*([^\)]+)\)',d[k])]).reshape(shape,order='F')
    def real(k):return np.array([float(x) for x in d[k].split()])
    m=real('MFe'); nu=real('MFv')
    if np.any(nu): raise ValueError('massless internal neutrinos required')
    S={s:real('M'+s) for s in ('hh','Ah','Hm')}
    G={s:np.array([c('cplcFeFe'+s+x,(3,3,2)) for x in 'LR']) for s in ('hh','Ah')}
    V=np.array([c('cplFvFecHm'+x,(3,3,3)) for x in 'LR'])
    Vback=np.array([c('cplcFeFvHm'+x,(3,3,3)) for x in 'LR'])
    if np.max(abs(Vback-V[::-1].conj().transpose(0,2,1,3)))>=1e-12:
        raise ValueError('charged vertex conjugacy failed')
    if not all(np.max(abs(v-v[::-1].conj().transpose(0,2,1,3)))<1e-12 for v in G.values()):
        raise ValueError('neutral vertex conjugacy failed')
    if not all(np.max(abs(v[:,0,1,:]))<1e-14 and np.max(abs(v[:,1,0,:]))<1e-14 for v in G.values()):
        raise ValueError('requires tree mu-e texture zeros')
    ahh=c('cplAhAhhh',(2,2,2)); hhh=c('cplhhhhhh',(2,2,2))
    # iPi(p) with two vertices i*c and propagators i^2: sign +i.
    # For on-shell incoming lepton i, Pi*u_i = (r_L P_L+r_R P_R)u_i.
    def incoming(ext,a,o,i):
        ans=np.zeros(2,complex)
        for j in range(3):
            if i==j:continue
            for s,ms in S.items():
                f=nu if s=='Hm' else m
                c1=V if s=='Hm' else G[s];c2=Vback if s=='Hm' else G[s]
                for b,sb in enumerate(ms):
                    for k,fk in enumerate(f):
                        b0,bp=b_integrals(fk**2,sb**2,Q2)
                        # slash p P_X acting on u_i exchanges chirality.
                        r=fk*b0*c2[:,j,k,b]*c1[:,k,i,b]+m[i]*bp*c2[:,j,k,b]*c1[::-1,k,i,b]
                        ans+=G[ext][:,o,j,a]*(m[j]*r+m[i]*r[::-1])/(m[i]**2-m[j]**2)
        return K*ans
    out={};parts={}
    for ext in ('hh','Ah'):
        out[ext]=[];parts[ext]=[]
        for a in range(2):
            o,i=0,1
            wave=incoming(ext,a,o,i)+incoming(ext,a,i,o)[::-1].conj()
            sff=np.zeros(2,complex); fss=np.zeros(2,complex)
            for s in ('hh','Ah'):
                for b,sb in enumerate(S[s]):
                    for k,mk in enumerate(m):
                        for j,mj in enumerate(m):
                            Ik,Im=triangle(mk**2,mj**2,sb**2,Q2)
                            sff+=K*G[s][:,k,i,b]*G[s][:,o,j,b]*(G[ext][::-1,j,k,a]*Ik+G[ext][:,j,k,a]*mk*mj*Im)
            # Three real neutral scalar vertex i*c; FSS numerator mass term only
            # at zero external momenta. Charged FSS proportional to m_nu=0.
            for s,t in ((('hh','hh'),('Ah','Ah')) if ext=='hh' else (('hh','Ah'),('Ah','hh'))):
                for b,sb in enumerate(S[s]):
                    for e,te in enumerate(S[t]):
                        tr=(hhh[a,e,b] if s=='hh' else ahh[e,b,a]) if ext=='hh' else (ahh[a,e,b] if s=='hh' else ahh[a,b,e])
                        for k,mk in enumerate(m):
                            Im=triangle(mk**2,te**2,sb**2,Q2)[1]
                            fss+=K*G[s][:,k,i,b]*G[t][:,o,k,e]*tr*mk*Im
            out[ext].append(wave+sff+fss);parts[ext].append({'wave':wave,'sff':sff,'fss':fss})
        out[ext]=np.array(out[ext])
    return out,parts,c,real

def ser(x):return np.stack([np.asarray(x).real,np.asarray(x).imag],axis=-1).tolist()
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('scale',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    a0,q0=49.,121.
    if not np.allclose(triangle(a0,a0,a0,q0),[-np.log(a0/q0)-.5,-1/(2*a0)],rtol=1e-12,atol=1e-14):
        raise ValueError('equal-mass kernel limit failed')
    r=json.loads((a.scale/'scale-comparison.json').read_text());result={'status':'SCALAR_ONLY_ZERO_MOMENTUM_DIAGNOSTIC','cases':{}}
    for name,b in r['cases'].items():
        result['cases'][name]={}
        for scale,factor in [('half',.5),('nominal',1.),('double',2.)]:
            log=(a.scale/'lfv-scaletrace'/scale/name/'run.log').read_text();g,parts,c,real=evaluate(log,(b['Q_GeV']*factor)**2)
            coef=b['coefficients']; rows={}
            for q,typ,j,stem in [('u','Fu',0,'PSOlluu'),('d','Fd',0,'PSOlldd'),('s','Fd',1,'PSOlldd'),('c','Fu',1,'HEAVY_c_PSOlluu'),('b','Fd',2,'HEAVY_b_PSOlldd'),('t','Fu',2,'HEAVY_t_PSOlluu'),('e','Fe',0,'PSO4l')]:
                pred=np.zeros((2,2),complex)
                for ext in ('hh','Ah'):
                    dest=np.array([c('cplc'+typ+typ+ext+X,(3,3,2))[j,j,:] for X in 'LR']).T
                    pred-=np.einsum('ax,ay,a->xy',g[ext],dest,1/real('M'+ext)**2)
                nat=np.array([[complex(*coef[f'{stem}S{X}{Y}:2,1,{j+1},{j+1}'][scale]) for Y in 'LR'] for X in 'LR'])
                norm=max(np.linalg.norm(nat),np.linalg.norm(pred),1e-300)
                rows[q]={'independent':ser(pred),'native':ser(nat),'opposite_sign_relative':float(np.linalg.norm(pred+nat)/norm),'same_sign_relative':float(np.linalg.norm(pred-nat)/norm)}
            result['cases'][name][scale]={'vertices':{k:ser(v) for k,v in g.items()},'parts':{k:[{l:ser(w) for l,w in z.items()} for z in v] for k,v in parts.items()},'coefficients':rows}
            print(name,scale,[(k,v['opposite_sign_relative']) for k,v in rows.items()],flush=True)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
