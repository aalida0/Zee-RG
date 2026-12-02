"""Independent checks for the complex Zee scalar/top subsystem.
Run from the repository root: python -m pytest -q validation/test_complex_rg_audit.py
The PyR@TE export has only top Yukawas: these are NOT full-flavour tests.
"""
import inspect
import numpy as np
from zee import rgfull as F, rge, rgeq, vac, bfb2
from validation import pyrate_RGEs_2loop_full as P

K = 1/(16*np.pi**2)
IM = [4,5,6,9]
def reference_top(g, yt, rt, c):
    args = dict(nLoop=1, g1=g[0],g2=g[1],g3=g[2],yt=np.conj(yt),rho=np.conj(rt))
    args.update(zip([f'l{i}' for i in range(1,11)]+['lh'],c))
    # Export uses four-component up Yukawas; tensor engine uses conjugate Weyl coefficients.
    out = K*np.array([getattr(P,name)(**{k:args[k] for k in inspect.signature(getattr(P,name)).parameters}) for name in ['beta_g1','beta_g2','beta_g3','beta_yt','beta_rho']+[f'beta_l{i}' for i in range(1,11)]+['beta_lh']])
    out[3:5] = out[3:5].conj()
    return out

def test_complex_top_against_pyrate():
    rng=np.random.default_rng(20261202)
    Z=np.zeros((3,3),complex)
    for _ in range(12):
        c=rng.uniform(-.7,.7,11).astype(complex); c[IM]+=1j*rng.uniform(-.4,.4,4)
        g=np.array([.36,.64,1.05]); yt,rt=rng.uniform(-.8,.8,2)
        q=np.r_[c.real,c.imag[IM]]
        z=F.pack(g,yt,rt,0.,0.,Z,Z,Z,q)
        dz=F.rhs(0,z)
        ref=reference_top(g,yt,rt,c)
        got=np.r_[dz[:5],F.quartic_c(dz[61:])]
        np.testing.assert_allclose(got,ref,rtol=1e-8,atol=2e-11)
        assert F.rhs(0,z,return_resid=True)[0]<2e-11

def test_quark_phase_projection_counterexample():
    # A finite imaginary beta is generated even for real boundary quark Yukawas.
    # This documents the legacy projection rather than treating it as acceptable.
    g=np.array([.36,.64,1.05]); Z=np.zeros((3,3),complex)
    Y1=Z.copy();Y2=Z.copy();Y1[2,2]=.02;Y2[2,2]=.5j
    Y=F.build_Y(Y1,Y2,Z,.8,0.,0.,0.)
    b=rge.beta_Y(Y,g,F.casimirs(g))
    raw=(b[6,F.TC,F.TL]-1j*b[7,F.TC,F.TL])/np.sqrt(2)
    np.testing.assert_allclose(raw,-1j*K*.8*.02*.5,atol=2e-13)
    # Legacy RHS discards imaginary part; this test deliberately records the bug.
    d=F.rhs(0,F.pack(g,.8,0.,0.,0.,Y1,Y2,Z,np.zeros(15)))
    assert abs(d[4]-raw.real)<1e-13
    assert abs(raw.imag)>1e-5

def test_rephasing_and_flat_boundary():
    c=np.array([.7,.8,.2,.1,.02+.11j,.03+.04j,-.05+.02j,.3,.2,.03-.04j,.4],complex)
    a=.731; d=c.copy();d[4]*=np.exp(-2j*a);d[[5,6,9]]*=np.exp(-1j*a)
    np.testing.assert_allclose(vac.unit_max(c),vac.unit_max(d),atol=2e-10)
    np.testing.assert_allclose(bfb2.min_vred(c),bfb2.min_vred(d),atol=2e-7)
    # Analytic exact-flat singlet edge: B<0 is unbounded even for arbitrarily small B.
    flat=np.zeros(11);flat[:2]=1.;flat[7]=-1e-13
    # The legacy helper misses this due to its tolerance. The production gate
    # rejects lambda_h<=0 anyway; classify as a limitation, not a false PASS.
    assert bfb2.vred(flat,np.array([1.,0.,0.]))>=0

def test_complex_quark_prototype_closure():
    from zee import rgcomplex_audit as C
    rng=np.random.default_rng(16);g=np.array([.36,.64,1.05])
    for _ in range(3):
        rand=lambda: .08*(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))
        Y1,Y2,A=rand(),rand(),rand();f=(A-A.T)/2
        q=rng.normal(size=15)*.15
        y=np.array([.8,-.4,.02,-.01])+1j*np.array([.02,.04,-.003,.001])
        z=C.pack(g,*y,Y1,Y2,f,q)
        assert np.allclose(C.unpack(z)[1:5],y)
        r=C.rhs(0,z,return_resid=True)
        assert r['quartic']<2e-11 and r['yukawa']<2e-11
        d=C.unpack(C.rhs(0,z))
        assert np.max(np.abs(d[7]+d[7].T))<2e-13

def test_complex_top_quarks_against_pyrate():
    from zee import rgcomplex_audit as C
    rng=np.random.default_rng(37);g=np.array([.36,.64,1.05]);Z=np.zeros((3,3),complex)
    for _ in range(6):
        c=rng.uniform(-.7,.7,11).astype(complex);c[IM]+=1j*rng.uniform(-.4,.4,4)
        yt,rt=rng.uniform(-.8,.8,2)+1j*rng.uniform(-.2,.2,2)
        dz=C.rhs(0,C.pack(g,yt,rt,0.,0.,Z,Z,Z,c))
        d=C.unpack(dz)
        got=np.r_[d[0],d[1],d[2],F.quartic_c(d[8])]
        np.testing.assert_allclose(got,reference_top(g,yt,rt,c),rtol=1e-8,atol=2e-11)
