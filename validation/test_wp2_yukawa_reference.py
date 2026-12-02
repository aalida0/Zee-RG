"""Independent published 2HDM Yukawa limit (Ferreira, Lavoura, Silva, arXiv:1001.2561 Eqs. 3-6), plus Zee f normalisation and basis covariance.
All quantities in reference are four-component left-right matrices. No new two-loop calculation.
"""
import numpy as np
from zee import rgcomplex_audit as C, rgfull as F, rge
K=1/(16*np.pi**2)

def reference(g,u,d,L):
    gp,gw,gs=g
    du=np.zeros(2,complex);dd=np.zeros(2,complex);dL=np.zeros_like(L)
    for k in range(2):
        du[k]=(-8*gs**2-9*gw**2/4-17*gp**2/12)*u[k]
        dd[k]=(-8*gs**2-9*gw**2/4-5*gp**2/12)*d[k]
        dL[k]=(-9*gw**2/4-15*gp**2/4)*L[k]
        for j in range(2):
            T=3*(d[k]*d[j].conjugate()+u[k].conjugate()*u[j])+np.trace(L[k]@L[j].conj().T)
            dd[k]+=T*d[j]-2*u[j]*u[k].conjugate()*d[j]+d[k]*(1.5*abs(d[j])**2+.5*abs(u[j])**2)
            du[k]+=T.conjugate()*u[j]-2*d[j]*d[k].conjugate()*u[j]+u[k]*(1.5*abs(u[j])**2+.5*abs(d[j])**2)
            dL[k]+=T*L[j]+L[k]@L[j].conj().T@L[j]+.5*L[j]@L[j].conj().T@L[k]
    return K*du,K*dd,K*dL

def test_published_2hdm_matrix_limit():
    rng=np.random.default_rng(20261202)
    g=np.array([.36,.64,1.05]);Z=np.zeros((3,3),complex)
    for i in range(8):
        u=(rng.normal(size=2)+1j*rng.normal(size=2))*.3
        d=(rng.normal(size=2)+1j*rng.normal(size=2))*.07
        L=(rng.normal(size=(2,3,3))+1j*rng.normal(size=(2,3,3)))*.1
        z=C.pack(g,*u.conj(),*d.conj(),*L.conj(),Z,np.zeros(11))
        beta=C.unpack(C.rhs(0,z)); bu,bd,bL=reference(g,u,d,L)
        np.testing.assert_allclose(np.array(beta[1:3]).conj(),bu,atol=2e-12,rtol=1e-9)
        np.testing.assert_allclose(np.array(beta[3:5]).conj(),bd,atol=2e-12,rtol=1e-9)
        np.testing.assert_allclose(np.array(beta[5:7]).conj(),bL,atol=2e-12,rtol=1e-9)
        np.testing.assert_allclose(beta[7],0,atol=1e-13)

def test_singlet_only_and_lepton_rephasing():
    # 2f Weyl vertex, f12=a, other Yukawas absent. 16pi² beta_f=(12|a|²-3/2 g'^2-9/2 g²)f
    # Pure-f coefficient tested separately against the explicit two independent Weyl pairs.
    g=np.array([.36,.64,1.05]);Z=np.zeros((3,3),complex);f=Z.copy();f[0,1]=.07+.02j;f[1,0]=-f[0,1]
    z=C.pack(g,0,0,0,0,Z,Z,f,np.zeros(11));b=C.unpack(C.rhs(0,z))
    # The explicit Weyl calculation: external fermion anomalous term 4|a|², scalar trace 8|a|²; vertex term zero.
    np.testing.assert_allclose(b[7],K*(12*abs(f[0,1])**2-1.5*g[0]**2-4.5*g[1]**2)*f,atol=2e-13)
    rng=np.random.default_rng(21);L=(rng.normal(size=(2,3,3))+1j*rng.normal(size=(2,3,3)))*.03
    ph=np.exp(1j*rng.uniform(-2,2,3));pe=np.exp(1j*rng.uniform(-2,2,3))
    Lp=L*ph[None,:,None]*pe[None,None,:];fp=f*ph[:,None]*ph[None,:]
    z=C.pack(g,.8,-.4,.02,-.01,*L,f,np.zeros(11));zp=C.pack(g,.8,-.4,.02,-.01,*Lp,fp,np.zeros(11))
    b=C.unpack(C.rhs(0,z));bp=C.unpack(C.rhs(0,zp))
    for j in (5,6):np.testing.assert_allclose(bp[j],b[j]*ph[:,None]*pe[None,:],atol=2e-12)
    np.testing.assert_allclose(bp[7],b[7]*ph[:,None]*ph[None,:],atol=2e-12)
    np.testing.assert_allclose(bp[8],b[8],atol=2e-12)
