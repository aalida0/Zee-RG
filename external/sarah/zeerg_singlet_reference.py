#!/usr/bin/env python3
"""Massless-neutrino charged-scalar reference in the existing Zee-RG convention.
Outputs are candidate matching coefficients, not a certified LFV gate.
"""
import argparse, json, math
from pathlib import Path
import numpy as np
from scipy.integrate import quad
from zeerg_singlet_native_audit import parse_log
K=1/(16*math.pi**2)

def kernels(masses):
    a,b=np.asarray(masses,float)**2
    if not np.all(np.isfinite([a,b])) or min(a,b)<=0:raise ValueError('positive masses required')
    # Direct Feynman parameter integral: sigma_b(0,a)=-1/(18a).
    photon=np.array([-quad(lambda t:t*t/6,0,1,epsabs=1e-14)[0]/q for q in (a,b)])
    # Faa+Fbb-2Fab, stable symmetric expression for near degeneracy.
    x=(b-a)/(a+b)
    if abs(x)>=1:raise ValueError('unresolved mass hierarchy')
    z=.5*quad(lambda t:np.log1p(-x*x)-np.log1p(-x*x*t*t),0,1,epsabs=1e-15,epsrel=1e-12)[0]
    # I_v(0,a,b)=integral_0^1 dt / [(1-t)*a+t*b].
    box=np.array([[quad(lambda t:1/((1-t)*p+t*q),0,1,epsabs=0,epsrel=1e-12)[0] for q in (a,b)] for p in (a,b)])
    return photon,z,box

def reference(F,D,masses,U,S,J=0,I=1):
    F,D=np.asarray(F,complex),np.asarray(D,complex);U,S=np.asarray(U,float),np.asarray(S,float)
    if F.shape!=(3,3) or D.shape!=(3,3) or not np.allclose(F,-F.T,rtol=0,atol=1e-14):raise ValueError('invalid Yukawas')
    if not np.allclose(np.array([U,S])@np.array([U,S]).T,np.eye(2),rtol=0,atol=1e-12):raise ValueError('nonorthogonal charged rotation')
    if J==I:raise ValueError('LFV transition required')
    G=F.conj().T@F;H=D.conj().T@D;ph,z,B=kernels(masses);w=U*S
    # Z scalar charges g_ab=sW^2 delta_ab - U_a U_b/2.
    # In the singlet channel g_nu^R-g_e^L=-sW^2; diagonal
    # terms cancel, leaving +G_JI sum_ab w_a w_b F_ab/(32pi^2).
    aL=K*G[J,I]*np.dot(S*S,ph)
    zL=K/2*G[J,I]*w[0]**2*z
    # Direct 3-body charged-scalar box, following existing doublet
    # crossed-flow coefficient -I_v/(64pi^2). These signs are
    # candidate extensions of the existing convention, not a fresh
    # independent spinor/Fierz derivation of the mixed box.
    bLL=-K/4*G[J,I]*G[J,J]*((S*S)@B@(S*S))
    bRL=-K/4*H[J,I]*G[J,J]*(w@B@w)
    bLR=-K/4*G[J,I]*H[J,J]*(w@B@w)
    return dict(aL=aL,zL=zL,box_LL=bLL,box_RL=bRL,box_LR=bLR)

def serial(z):return [float(z.real),float(z.imag)]
def unit_tests():
    F=np.array([[0,0,.001],[0,0,-.002],[-.001,.002,0]],complex);D=np.diag([.01,.02,.03]).astype(complex);D[2,1]=.003;D[2,0]=.004j
    t=.37;U=np.array([np.cos(t),-np.sin(t)]);S=np.array([np.sin(t),np.cos(t)])
    a=reference(F,D,[400,800],U,S);b=reference(F,D,[800,400],U[::-1],S[::-1]);c=reference(2*F,D,[400,800],U,S)
    for k in a:
        assert np.allclose(a[k],b[k],rtol=1e-12,atol=1e-30)
        assert np.allclose(c[k],a[k]*(16 if k=='box_LL' else 4),rtol=1e-12,atol=1e-30)
    assert reference(F,D,[400,400],U,S)['zL']==0
    assert reference(F,D,[400,800],[1,0],[0,1])['zL']==0
    assert abs(reference(F,D,[400,400],U,S)['box_RL'])<1e-30
    assert all(v==0 for v in reference(0*F,D,[400,800],U,S).values())
    # Decoupling: photon and boxes scale as inverse mass squared; Z at
    # fixed mixing is not a fixed-trilinear decoupling trajectory.
    d=reference(F,D,[800,1600],U,S)
    for k in ('aL','box_LL','box_RL','box_LR'):assert np.allclose(d[k],a[k]/4,rtol=1e-12,atol=1e-30)
    # Complex phase algebra only, not a native complex-F validation.
    f2=F.astype(complex);f2[0,2]*=1j;f2[2,0]=-f2[0,2]
    assert np.allclose(reference(f2,D,[400,800],U,S)['aL'],-1j*a['aL'],rtol=1e-12,atol=1e-30)
    return 'PASS'

def semileptonic_raw_reference(data,F,S,m):
    """Independent Euclidean integral and explicit flavour contractions in
    the *native raw* box convention. Not an independent Fierz-sign proof.
    Only the two charged-scalar F^2 topology; the W-H terms contain the
    missing F_e_mu vertex at these texture-zero points.
    """
    if max(abs(F[0,1]),abs(F[1,0]))>1e-14:raise ValueError('texture zero required')
    G=(F.conj().T@F)[0,1];res={}
    edges=np.r_[0.,10.**np.arange(-16,0),1.]
    for q in 'du':
        for X in 'LR':
            c=0j;ch=('R' if X=='L' else 'L') if q=='d' else X
            a=data['cplcFdFuHm'+ch].reshape(3,3,3,order='F')
            b=data['cplcFuFdcHm'+('R' if ch=='L' else 'L')].reshape(3,3,3,order='F')
            if np.max(abs(a-b.conj().transpose(1,0,2)))>1e-12:raise ValueError('charged quark conjugacy')
            for n,mq in enumerate(data['MFu' if q=='d' else 'MFd']):
                for i,A in enumerate(m*m):
                    for j,B in enumerate(m*m):
                        t=max(A,B,mq**2)
                        fn=lambda x:t*t*x/((t*x+mq**2*(1-x))*(t*x+A*(1-x))*(t*x+B*(1-x)))
                        v=sum(quad(fn,lo,hi,epsabs=1e-25,epsrel=1e-11)[0] for lo,hi in zip(edges[:-1],edges[1:]))
                        prod=a[0,n,i+1]*b[n,0,j+1] if q=='d' else a[n,0,i+1]*b[0,n,j+1]
                        c+=K/4*G*S[i]*S[j]*prod*v*(1 if q=='d' else -1)
            res[q+X]=c
    return res

def compare(native,scale):
    result={}
    for bp,rows in native['cases'].items():
        data=parse_log(scale/'lfv-scaletrace'/'nominal'/bp/'run.log')
        F=data['Fzee'].reshape(3,3,order='F');D=data['Ye2W'].reshape(3,3,order='F').conj().T;P=data['ZP'].reshape(3,3,order='F')
        if np.max(abs(F.imag))>1e-14:raise ValueError('native test only for real F')
        m=data['MHm'][1:];U=P[1:,1];S=P[1:,2];v=reference(F,D,m,U,S)
        e=data['cplcFeFeVPL'][0].real;gz=-2*data['cplFvFvVZL'][0].real;mz=data['MVZ'][0]
        tests={}
        def check(name,pred,raw,sign):
            denom=max(abs(pred),abs(raw),1e-300)
            tests[name]={'reference':serial(pred),'native':serial(raw),'comparison_sign':sign,'relative_residual':float(abs(pred-sign*raw)/denom)}
        check('photon_aL',v['aL'],complex(*rows['Gamma2l:OA1L']['pure_f'])/e,1)
        for q,typ,routine,stem in [('d','Fd','PengV2L2d','PVOlldd'),('u','Fu','PengV2L2u','PVOlluu'),('e','Fe','PengV4L','PVO4l')]:
            for ch in 'LR':
                gq=-data['cplc'+typ+typ+'VZ'+ch][0].real/gz
                p=-gz**2/mz**2*gq*v['zL']
                check('Z_'+q+'L'+ch,p,complex(*rows[f'{routine}:{stem}VL{ch}']['pure_f']),-1)
        for ch,part in [('LL','F4'),('RL','F2'),('LR','F2')]:
            check('box_'+ch,v['box_'+ch],complex(*rows['Box4L:BO4lV'+ch][part]),-1)
        for k,p in semileptonic_raw_reference(data,F,S,m).items():
            q,ch=k;check('semileptonic_raw_'+k,p,complex(*rows[f'Box2L2{q}:BOll{q}{q}VL{ch}']['pure_f']),1)
        result[bp]={'coefficients':{k:serial(x) for k,x in v.items()},'tests':tests,'max_comparison_residual':max(x['relative_residual'] for x in tests.values())}
        if result[bp]['max_comparison_residual']>1e-8:raise ValueError(f'coefficient comparison mismatch {bp} {tests}')
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--native-result',type=Path,required=True);p.add_argument('--scale',type=Path,required=True);p.add_argument('--reference',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    out={'status':'MAGNITUDE_AND_COMPLEX_STRUCTURE_CHECK_ONLY_SIGN_MATCHING_PENDING','unit_tests':unit_tests(),'native':compare(json.loads(a.native_result.read_text()),a.scale)}
    if a.reference:
        b=json.loads(a.reference.read_text());out['archive']={}
        for name,x in b['benchmarks'].items():
            z=np.asarray(x['D_LR_re_im']);D=z[...,0]+1j*z[...,1];F=np.asarray(x['Fzee_2f']);P=np.asarray(x['rotation_charged']);m=[x['masses']['h1'],x['masses']['h2']]
            out['archive'][name]={k:serial(v) for k,v in reference(F,D,m,P[1:,1],P[1:,2]).items()}
    a.output.write_text(json.dumps(out,indent=2)+'\n')
    for bp,r in out['native'].items():print(bp,'max residual',r['max_comparison_residual'],r['coefficients'])
if __name__=='__main__':main()
