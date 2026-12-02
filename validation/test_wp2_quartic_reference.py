"""Independent field-space test of the one-loop quartic beta function.
The effective-potential RG identity tests the quartic contractions including all
third-generation and lepton/singlet Yukawas. It shares the Lagrangian Yukawa
tensor and gauge representations, not an independent full PyR@TE export.
"""
import numpy as np
from zee import rgfull as F, rgcomplex_audit as C, rgeq
from validation.complex_scalar_reference import tensor
K=1/(16*np.pi**2)

def test_field_space_beta_identity():
    rng=np.random.default_rng(20261202)
    g=np.array([.36,.64,1.05])
    for _ in range(8):
        y=(rng.normal(size=4)+1j*rng.normal(size=4))*.2
        L=(rng.normal(size=(2,3,3))+1j*rng.normal(size=(2,3,3)))*.1
        A=(rng.normal(size=(3,3))+1j*rng.normal(size=(3,3)))*.06
        f=(A-A.T)/2
        c=rng.uniform(-.7,.7,11).astype(complex);c[F.IMAG_IDX]+=1j*rng.uniform(-.4,.4,4)
        Y=F.build_Y(*L,f,*y)
        lam=tensor(c)
        d=C.unpack(C.rhs(0,C.pack(g,*y,*L,f,c)))
        bl=tensor(F.quartic_c(d[8]))
        th=np.asarray(rgeq._gens(*g[:2]));C2=-sum(t@t for t in th)
        gamma=np.array([[np.trace(a.conj().T@b).real for b in Y] for a in Y])-3*C2
        for _ in range(5):
            p=rng.normal(size=10);p/=np.linalg.norm(p)
            H=np.einsum('abcd,c,d->ab',lam,p,p)/2
            mf=np.einsum('a,aij->ij',p,Y);FF=mf.conj().T@mf
            w=th@p;VV=w@w.T
            grad=np.einsum('abcd,b,c,d->a',lam,p,p,p)/6
            ref=K*(.5*np.trace(H@H)-np.trace(FF@FF).real+1.5*np.trace(VV@VV)+grad@gamma@p)
            got=np.einsum('abcd,a,b,c,d',bl,p,p,p,p)/24
            np.testing.assert_allclose(got,ref,atol=2e-12,rtol=1e-9)
