#!/usr/bin/env python3
"""Physical scalar semileptonic box audit, not a complete conversion gate."""
import argparse,json,tempfile
from pathlib import Path
from functools import lru_cache
import numpy as np
from scipy.integrate import quad
import zeerg_singlet_native_audit as h
K=1/(16*np.pi**2); CH='LR'; KEYS=[t+x+y for t in 'VS' for x in CH for y in CH]
def zero():return dict.fromkeys(KEYS,0j)
def arr(d,k,n):return d[k].reshape(3,3,n,order='F')
@lru_cache(None)
def integrals(f,g,a,b):
    """I_v and m_f*m_g I_s, via Euclidean radial quadrature."""
    scale=max(f,g,a,b);e=np.unique(np.r_[0.,10.**np.arange(-16,0),.5,1-10.**np.arange(-16,0),1.])
    def moment(p):
        def fun(x):
            v=scale*x;w=1-x
            return scale*v**p*w**(2-p)/np.prod([v+z*w for z in (f,g,a,b)])
        return sum(quad(fun,l,r,epsabs=1e-25,epsrel=3e-11)[0] for l,r in zip(e[:-1],e[1:]))
    return moment(2),np.sqrt(f*g)*moment(1) if f*g>0 else 0.
def neutral(d,q,j=0):
    # Incoming lepton A, outgoing B, incoming quark C, outgoing D.
    # AD/CB gives k,k on fermion lines; AC/BD gives k,-k.
    # Wick rotation gives minus for k^2, plus for m_f*m_g.
    typ='F'+q;ms=[];L=[];Q=[]
    for name,ids in [('hh',(0,1)),('Ah',(1,))]:
        for a in ids:
            ms.append(d['M'+name][a]);L.append({x:arr(d,'cplcFeFe'+name+x,2)[:,:,a] for x in CH});Q.append({x:arr(d,'cplc'+typ+typ+name+x,2)[:,:,a] for x in CH})
    out=zero()
    for a,A in enumerate(ms):
        for b,B in enumerate(ms):
            for k,m in enumerate(d['MFe']):
                for n,mq in enumerate(d['M'+typ]):
                    Iv,Is=integrals(float(m*m),float(mq*mq),float(A*A),float(B*B))
                    for X,Xb in [('L','R'),('R','L')]:
                        lv=L[b][Xb][0,k]*L[a][X][k,1];ls=L[b][X][0,k]*L[a][X][k,1]
                        for Y,Yb in [('L','R'),('R','L')]:
                            same=Q[a][Yb][j,n]*Q[b][Y][n,j];opp=Q[b][Yb][j,n]*Q[a][Y][n,j]
                            out['V'+X+Y]+=K/4*Iv*lv*(opp-same)
                            same=Q[a][Y][j,n]*Q[b][Y][n,j];opp=Q[b][Y][j,n]*Q[a][Y][n,j]
                            out['S'+X+Y]+=K*Is*ls*(opp+same)
    return out

def charged(d,q,j=0):
    # Charged scalar allows AD/CB for down, AC/BD for up only.
    li={x:arr(d,'cplFvFecHm'+x,3) for x in CH};lo={x:arr(d,'cplcFeFvHm'+x,3) for x in CH}
    qin,qout=('cplcFuFdcHm','cplcFdFuHm') if q=='d' else ('cplcFdFuHm','cplcFuFdcHm')
    qi={x:arr(d,qin+x,3) for x in CH};qo={x:arr(d,qout+x,3) for x in CH}
    for a,b in [(li,lo),(qi,qo)]:
        for x,y in [('L','R'),('R','L')]:
            if np.max(abs(a[x]-b[y].conj().transpose(1,0,2)))>1e-12:raise ValueError('vertex hermiticity')
    if np.max(abs(d['MFv']))!=0:raise ValueError('massless neutrinos required')
    out=zero();ms=d['MHm'];mqs=d['MFu' if q=='d' else 'MFd']
    for a in (1,2):
        for b in (1,2):
            for n,mq in enumerate(mqs):
                Iv,_=integrals(0.,float(mq*mq),float(ms[a]**2),float(ms[b]**2))
                for X,Xb in [('L','R'),('R','L')]:
                    lv=lo[Xb][0,:,b]@li[X][:,1,a]
                    for Y,Yb in [('L','R'),('R','L')]:
                        prod=-qo[Yb][j,n,a]*qi[Y][n,j,b] if q=='d' else qo[Yb][j,n,b]*qi[Y][n,j,a]
                        out['V'+X+Y]+=K/4*Iv*lv*prod
    return out

def isolate(data,kind):
    r={k:v.copy() for k,v in data.items()}
    for k in r:
        if not k.startswith('cpl'):continue
        if any(s in k for s in ('VZ','VWm','VP')):r[k]*=0
        if k.endswith(('AhL','AhR','HmL','HmR')):r[k][:9]=0
        if kind=='neutral' and 'Hm' in k:r[k]*=0
        if kind=='charged' and ('hh' in k or 'Ah' in k):r[k]*=0
    return r

def compare(pred,raw,stem):
    out={}
    for typ in 'VS':
        keys=[k for k in KEYS if k[0]==typ];n=np.array([raw[stem+k] for k in keys]);p=np.array([pred[k] for k in keys]);den=max(np.linalg.norm(n),np.linalg.norm(p),1e-300)
        out[typ]={'opposite_sign_relative':float(np.linalg.norm(p+n)/den),'same_sign_relative':float(np.linalg.norm(p-n)/den),'native':{k:h.ser(v) for k,v in zip(keys,n)},'physical':{k:h.ser(v) for k,v in zip(keys,p)}}
    return out

def aligned_projection(d,tb):
    """Restore tree-level quark alignment at the same native inputs.
    A controlled projection, not the exact archived SM matching prescription.
    """
    r={k:v.copy() for k,v in d.items()};v=d['v1'][0];Z=d['ZH'].reshape(2,2,order='F');A=d['ZA'].reshape(2,2,order='F');P=d['ZP'].reshape(3,3,order='F');g2=d['g2'][0]
    V=-np.sqrt(2)/g2*d['cplcFuFdcVWmL'].reshape(3,3,order='F')
    if np.max(abs(V@V.conj().T-np.eye(3)))>1e-10:raise ValueError('CKM not unitary')
    def store(key,x):r[key]=np.asarray(x).ravel(order='F')
    for q,sgn in [('u',1),('d',-1)]:
        M=np.diag(d['MF'+q]/v);typ='F'+q
        for name,rot,phase in [('hh',Z,-1),('Ah',A,1j*sgn)]:
            c=np.stack([phase*M*(z[0]-tb*z[1]) for z in rot],axis=-1).astype(complex)
            store('cplc'+typ+typ+name+'R',c);store('cplc'+typ+typ+name+'L',c.conj().transpose(1,0,2))
    for X,C in [('L',np.sqrt(2)/v*np.diag(d['MFu'])@V),('R',-np.sqrt(2)/v*V@np.diag(d['MFd']))]:
        c=np.stack([C*(z[0]-tb*z[1]) for z in P],axis=-1)
        store('cplcFuFdcHm'+X,c);store('cplcFdFuHm'+('R' if X=='L' else 'L'),c.conj().transpose(1,0,2))
    return r

def all_flavours(d):
    out={}
    for q,fl in [('d','dsb'),('u','uct')]:
        for j,k in enumerate(fl):
            n,c=neutral(d,q,j),charged(d,q,j)
            out[k]={x:n[x]+c[x] for x in KEYS}
    return out

def conversion_size(d,coeff):
    """LO scalar-density triangle ceiling and exact vector-only magnitude.
    This is a bound only on the calculated physical-scalar box subset.
    No arbitrary nucleon fractions or scalar-vector interference assumed.
    """
    masses=dict(zip('dsb',d['MFd']))|dict(zip('uct',d['MFu']))
    G=1.1663788e-5;mm=.1056583755;hbar=6.582119569e-25
    s={X:max(abs((coeff[q]['S'+X+'L']+coeff[q]['S'+X+'R'])/2/masses[q]) for q in masses) for X in CH}
    out={}
    for t,V,S,cap in [('Al',(.0161,.0173),(.0155,.0167),.7054e6),('Au',(.0974,.146),(.0614,.0918),13.07e6)]:
        vec=[];sc=[]
        for X,XS in [('L','R'),('R','L')]:
            cu=(coeff['u']['V'+X+'L']+coeff['u']['V'+X+'R'])/2;cd=(coeff['d']['V'+X+'L']+coeff['d']['V'+X+'R'])/2
            vec.append(-np.sqrt(2)/G*((2*cu+cd)*V[0]+(cu+2*cd)*V[1]));sc.append(np.sqrt(2)/G*.94*s[XS]*sum(S))
        pref=2*G**2*mm**5/(cap*hbar);vn=float(np.linalg.norm(vec));sn=float(np.linalg.norm(sc));out[t]={'vector_only_CR':pref*vn**2,'conditional_scalar_only_CR_ceiling':pref*sn**2,'conditional_coherent_box_CR_ceiling':pref*(vn+sn)**2}
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native',type=Path,required=True);p.add_argument('--common',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--reference',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    source=a.native/'Observables/FlavorKit_LFV_ZeeRG.f90'
    if h.sha(source)!=h.SRC_HASH:raise ValueError('wrong source')
    h.ROUTINES=('Box2L2d','Box2L2u');driver,inputs,outputs=h.make_driver(source.read_text())
    out={'status':'PHYSICAL_SCALAR_SEMILEPTONIC_BOX_DIAGNOSTIC_ONLY','source_sha256':h.sha(source),'library_sha256':{k:h.sha(a.common/'src'/k) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')},'cases':{}}
    if not np.allclose(integrals(100.,100.,100.,100.),[1/300,1/600],rtol=1e-12,atol=0):raise ValueError('equal-mass kernel failed')
    refdata=json.loads(a.reference.read_text())['benchmarks'];full=json.loads((a.scale/'scale-comparison.json').read_text())['cases']
    with tempfile.TemporaryDirectory() as t:
        t=Path(t);(t/'driver.f90').write_text(driver);flags=['-O0','-ffree-line-length-none','-ffunction-sections','-fdata-sections'];h.run(['gfortran','-c',*flags,*[str((a.common/'src'/k).resolve()) for k in ('Control.F90','Mathematics.f90','LoopFunctions.f90')]],t);h.run(['gfortran',*flags,'-Wl,--gc-sections','driver.f90','Control.o','Mathematics.o','LoopFunctions.o','-o','driver'],t)
        for bp in ('BP2_max_htaumu','BP5_baseline_median'):
            data=h.parse_log(a.scale/'lfv-scaletrace'/'nominal'/bp/'run.log');out['cases'][bp]={}
            for kind,ref in [('neutral',neutral),('charged',charged)]:
                raw=h.run_one(t/'driver',inputs,isolate(data,kind),1.,'full');r={}
                for q in 'du':
                    r[q]=compare(ref(data,q),raw,f'Box2L2{q}:BOll{q}{q}')
                    print(bp,kind,q,[(k,v['opposite_sign_relative'],v['same_sign_relative']) for k,v in r[q].items()],flush=True)
                out['cases'][bp][kind]=r
            rec=out['cases'][bp];rec['full_native_closure']={}
            for q in 'du':
                for typ in 'VS':
                    keys=[k for k in KEYS if k[0]==typ]
                    pred=np.array([sum(complex(*rec[kind][q][typ]['physical'][k]) for kind in ('neutral','charged')) for k in keys]);raw=np.array([complex(*full[bp]['coefficients'][f'BOll{q}{q}{k}:2,1,1,1']['nominal']) for k in keys]);norm=max(np.linalg.norm(raw),np.linalg.norm(pred),1e-300)
                    rec['full_native_closure'][q+typ]=float(np.linalg.norm(pred+raw)/norm)
            for kind,dd in [('native',data),('aligned_projection',aligned_projection(data,refdata[bp]['tb']))]:
                c=all_flavours(dd);rec[kind+'_all_flavours']={q:{k:h.ser(v) for k,v in row.items()} for q,row in c.items()};rec[kind+'_conversion_size']=conversion_size(dd,c)
            print(bp,'full closure',rec['full_native_closure'],'aligned',rec['aligned_projection_conversion_size'],flush=True)
    a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
