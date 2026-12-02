#!/usr/bin/env python3
"""Texture-zero scalar-density diagnostics at a specified matching boundary.
Not a production LFV gate. Run with extracted scale archive and exact
benchmark_tree_reference.json. Boundary convention is proposed, not adopted.
"""
import argparse,json,re
from pathlib import Path
import numpy as np
from scalar_vertex_reference import evaluate

def beta_lepton(Y1,Y2,F):
    # Reduced Weyl Yukawa beta: fermion anomalous dimensions and vertex terms.
    # Scalar anomalous dimensions must be combined with VEV/basis running.
    T=np.zeros((5,9,9),complex);Tc=T.copy()
    def add(M,k,a,b,c):
        M[k,a,b]+=c;M[k,b,a]+=c
    for k,Y in [(0,Y1),(2,Y2)]:
        for i in range(3):
            for j in range(3):
                add(Tc,k+1,6+j,3+i,Y[i,j]);add(Tc,k,6+j,i,Y[i,j])
    for i in range(3):
        for j in range(3):
            add(T,4,i,3+j,F[i,j]/2);add(T,4,3+i,j,-F[i,j]/2)
    Y=np.zeros((10,9,9),complex)
    for k in range(5):
        Y[2*k]=(T[k]+Tc[k])/np.sqrt(2);Y[2*k+1]=1j*(T[k]-Tc[k])/np.sqrt(2)
    Y2F=sum(b.conj().T@b for b in Y);Y2Ft=sum(b@b.conj().T for b in Y)
    out=np.array([.5*(Y2Ft@a+a@Y2F)+sum(2*b@a.conj().T@b for b in Y) for a in Y])/(16*np.pi**2)
    return [((out[k]+1j*out[k+1])/np.sqrt(2))[3:6,6:9] for k in (2,6)]
def mass_basis(Y1,Y2,F):
    B1,B2=beta_lepton(Y1,Y2,F);y=np.diag(Y1).real
    if not np.allclose(Y1,np.diag(y),rtol=0,atol=1e-14) or np.any(y<=0):
        raise ValueError('requires real positive diagonal Y1')
    L=np.zeros((3,3),complex);R=L.copy()
    for i in range(3):
        for j in range(3):
            if i!=j:
                L[i,j]=(B1[i,j]*y[j]+y[i]*B1[j,i].conj())/(y[j]**2-y[i]**2)
                R[i,j]=(y[i]*B1[i,j]+y[j]*B1[j,i].conj())/(y[j]**2-y[i]**2)
    return B1-L@Y1+Y1@R,B2-L@Y2+Y2@R
def ser(x):
    z=np.asarray(x);return np.stack((z.real,z.imag),axis=-1).tolist()
def cx(x):
    z=np.asarray(x);return z[...,0]+1j*z[...,1]
def diagoff(a):return a-np.diag(np.diag(a))
def trilinears(l,v,Z,A):
    l1,l2,l3,l4,l5,l6,l7=l[:7];t=l3+l4+l5
    T=np.array([[[3*l1,3*l6],[3*l6,t]],[[3*l6,t],[t,3*l7]]])
    B=np.array([[[l1,l6],[l6,l3+l4-l5]],[[l6,l5],[l5,l7]]])
    return -v*np.einsum('ai,bj,ck,ijk->abc',Z,Z,Z,T),-v*np.einsum('ai,bj,ck,kij->abc',A,A,Z,B)
def vertices(Y,D,F,Z,A,P):
    yh=np.stack([-(z[0]*Y+z[1]*D)/np.sqrt(2) for z in Z],axis=-1)
    ya=np.stack([-1j*(z[0]*Y+z[1]*D)/np.sqrt(2) for z in A],axis=-1)
    vr=np.stack([-(z[0]*Y+z[1]*D) for z in P],axis=-1)
    vl=np.stack([-z[2]*F for z in P],axis=-1)
    return {'cplcFeFehhR':yh,'cplcFeFehhL':yh.conj().transpose(1,0,2),
            'cplcFeFeAhR':ya,'cplcFeFeAhL':ya.conj().transpose(1,0,2),
            'cplFvFecHmL':vl,'cplFvFecHmR':vr,'cplcFeFvHmL':vr.conj().transpose(1,0,2),'cplcFeFvHmR':vl.conj().transpose(1,0,2)}
def encode(d):
    rows=[]
    for k,a in d.items():
        a=np.asarray(a).ravel(order='F')
        s=' '.join(f'({z.real:.17e},{z.imag:.17e})' for z in a) if np.iscomplexobj(a) else ' '.join(f'{z:.17e}' for z in a)
        rows.append(f'ZEERG_SCALE_INPUT {k} {s}')
    return '\n'.join(rows)+'\n'
def goldstone_change(log,z,w):
    for key,fac in [('MAh',z),('MHm',w)]:
        log,n=re.subn(rf'(ZEERG_SCALE_INPUT {key}\s+)([^\s]+)',lambda m:m[1]+str(float(m[2])*np.sqrt(fac)),log)
        if n!=1:raise ValueError('Goldstone mass anchor')
    return log
def fixed_boundary(log,Q0,quark_tb=None):
    g,parts,c,r=evaluate(log,Q0**2)
    D=c('Ye2W',(3,3)).conj().T;Y=c('Ye',(3,3)).conj().T;F=c('Fzee',(3,3))
    Z=r('ZH').reshape(2,2,order='F');A=r('ZA').reshape(2,2,order='F');P=r('ZP').reshape(3,3,order='F')
    if np.max(abs(F.imag))>1e-14 or np.max(abs(A-np.eye(2)))>1e-12 or np.max(abs(P[0]-[1,0,0]))>1e-12:raise ValueError('scope: real F and standard Goldstones')
    if max(abs(D[0,1]),abs(D[1,0]),abs(F[0,1]))>1e-14:raise ValueError('texture violated')
    checks={}
    for z,w in [(.1,.2),(.5,2.),(2.,.5),(10.,5.),(100.,100.)]:
        h,*_=evaluate(goldstone_change(log,z,w),Q0**2)
        checks[f'{z},{w}']={k:float(np.max(abs(h[k]-g[k]))) for k in g}
    b1,b2=mass_basis(Y,D,F)
    beta={'hh':np.array([[np.conj(b2[1,0])*z[1],b2[0,1]*z[1]] for z in Z])/np.sqrt(2),
          'Ah':np.array([[-1j*np.conj(b2[1,0])*z[1],1j*b2[0,1]*z[1]] for z in A])/np.sqrt(2)}
    if np.max(abs(diagoff(b1)))>1e-14:raise ValueError('mass-basis derivative check')
    scale={}
    for f in (.5,1.,2.):
        h,*_=evaluate(log,(f*Q0)**2)
        combined={k:h[k]+beta[k]*np.log(f) for k in h}
        scale[str(f)]={'vertex_absolute_residual':{k:float(np.max(abs(combined[k]-g[k]))) for k in h},
                       'vertices_including_G0':{k:ser(v) for k,v in combined.items()}}
    out={'boundary_Q_GeV':Q0,'internal_goldstone_mass_variation':checks,'tree_running_beta':{k:ser(x) for k,x in beta.items()},
         'scale_with_induced_tree':scale,'physical_vertices':{'h_H':ser(g['hh']),'A':ser(g['Ah'][1])},
         'external_G0_vertex':ser(g['Ah'][0]),'Goldstone_vertex_not_physical':True}
    if quark_tb is not None:
        v=r('v1')[0];m=r('Mhh')
        ratio=np.sum(g['hh']*(Z[:,0]-quark_tb*Z[:,1])[:,None]/(v*m[:,None]**2),axis=0)
        bounds={t:float(4*.1056583755**5/(cap*6.582119569e-25)*(.94*S)**2*np.sum(abs(ratio)**2)) for t,S,cap in [('Al',.0155+.0167,.7054e6),('Au',.0614+.0918,13.07e6)]}
        C=np.zeros((2,2),complex)
        for k,idx in [('hh',[0,1]),('Ah',[1])]:
            dest=np.array([c('cplcFeFe'+k+X,(3,3,2))[0,0,idx] for X in 'LR']).T
            C-=np.einsum('ax,ay,a->xy',g[k][idx],dest,1/r('M'+k)[idx]**2)
        rate=(.5*(abs(C[0,0])**2+abs(C[1,1])**2)+abs(C[0,1])**2+abs(C[1,0])**2)/(128*(1.1663787e-5)**2)
        out.update(Cq_over_mq_LR=ser(ratio),conditional_scalar_only_conversion_ceiling=bounds,physical_scalar_direct_4l=ser(C),physical_scalar_only_mu3e_BR=float(rate))
    return out
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--scale',type=Path,required=True);p.add_argument('--reference',type=Path,default=Path(__file__).with_name('benchmark_tree_reference.json'));p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    ref=json.loads(a.reference.read_text());out={'status':'RESTRICTED_SCALAR_BOUNDARY_DIAGNOSTIC_NOT_PHYSICS_ACCEPTANCE','native':{},'archive':{}}
    for name,b in ref['benchmarks'].items():
        if name!='BP1_max_mueg':
            log=(a.scale/'lfv-scaletrace'/'nominal'/name/'run.log').read_text();g,_,c,r=evaluate(log,91.1887**2)
            Y=c('Ye',(3,3)).conj().T;D=c('Ye2W',(3,3)).conj().T;F=c('Fzee',(3,3));Z=r('ZH').reshape(2,2,order='F');A=r('ZA').reshape(2,2,order='F');P=r('ZP').reshape(3,3,order='F')
            vv=vertices(Y,D,F,Z,A,P);hh,ah=trilinears(b['quartics'],r('v1')[0],Z,A);vv.update(cplhhhhhh=hh.astype(complex),cplAhAhhh=ah.astype(complex))
            err={k:float(np.max(abs(x-c(k,x.shape)))) for k,x in vv.items()}
            if max(err.values())>1e-10:raise ValueError(f'analytic vertex mismatch {err}')
            checks={k:float(np.max(abs(diagoff(c(k,(3,3)))))) for k in ['cplcFeFeVPL','cplcFeFeVPR','cplcFeFeVZL','cplcFeFeVZR','cplFvFecVWmL','cplFvFecVWmR']}
            checks['neutral_G0']=max(float(np.max(abs(diagoff(vv['cplcFeFeAh'+X][:,:,0])))) for X in 'LR')
            checks['charged_G']=max(float(np.max(abs(diagoff(vv['cplFvFecHm'+X][:,:,0])))) for X in 'LR')
            if max(checks.values())>1e-12:raise ValueError('flavour diagonal gauge/Goldstone check failed')
            projections={q:float(np.max(abs(np.diag(c('cplc'+typ+typ+'AhL',(3,3,2))[:,:,0]+c('cplc'+typ+typ+'AhR',(3,3,2))[:,:,0])))) for q,typ in [('leptons','Fe'),('up','Fu'),('down','Fd')]}
            v=r('v1')[0];l1,l2,l3,l4,l5,l6,l7=b['quartics'][:7]
            m22=b['masses']['A']**2-(l3+l4-l5)/2*ref['v']**2
            M=np.array([[l1*v*v,l6*v*v],[l6*v*v,m22+(l3+l4+l5)/2*v*v]])
            mat=Z@M@Z.T
            if np.max(abs(diagoff(mat)))>1e-6:raise ValueError('tree mixing mismatch')
            tree_log=log
            for key,ms in [('Mhh',np.sqrt(np.diag(mat))),('MAh',[r('MAh')[0],np.sqrt(m22+(l3+l4-l5)/2*v*v)])]:
                tree_log,n=re.subn(rf'(ZEERG_SCALE_INPUT {key}\s+)[^\n]+',lambda x:x[1]+' '.join(map(str,ms)),tree_log)
                if n!=1:raise ValueError('tree mass anchor')
            gt,*_=evaluate(tree_log,91.1887**2)
            out['native'][name]={'G0_norm_native_masses':float(np.linalg.norm(g['Ah'][0])), 'G0_norm_tree_masses':float(np.linalg.norm(gt['Ah'][0])), 'tree_vertex_errors':err,'gauge_goldstone_offdiagonal':checks,'external_G0_scalar_projection':projections,**fixed_boundary(log,91.1887)}
        v=ref['v'];m=np.array(ref['m_lep']);Y=np.diag(np.sqrt(2)*m/v).astype(complex);D=cx(b['D_LR_re_im']);F=np.array(b['Fzee_2f'],complex);Z=np.array(b['rotation_even']);A=np.eye(2);P=np.array(b['rotation_charged']);ms=b['masses'];Q0=min(ms[k] for k in ('H','A','h1'))
        vv=vertices(Y,D,F,Z,A,P);hh,ah=trilinears(b['quartics'],v,Z,A);vv.update(cplhhhhhh=hh.astype(complex),cplAhAhhh=ah.astype(complex))
        log=encode(dict(Ye=Y.conj().T,Ye2W=D.conj().T,Fzee=F,ZH=Z,ZA=A,ZP=P,v1=[v],MFe=m,MFv=[0.,0.,0.],Mhh=[ms['h'],ms['H']],MAh=[91.1887,ms['A']],MHm=[80.385,ms['h1'],ms['h2']],**vv))
        out['archive'][name]=fixed_boundary(log,Q0,b['tb'])
        x=out['archive'][name];print(name,'Q0',Q0,'C/mq',x['Cq_over_mq_LR'],'bounds',x['conditional_scalar_only_conversion_ceiling'],'3e',x['physical_scalar_only_mu3e_BR'],flush=True)
    a.output.write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':main()
