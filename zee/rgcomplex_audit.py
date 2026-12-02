"""Opt-in complex third-generation quark RG prototype; NOT independently validated.
Legacy production code and its real-quark state layout are untouched.
"""
import numpy as np
from . import rgfull as F, rge, rgeq

def pack(g, yt, rt, yb, rb, Y1, Y2, f, c):
    """State: legacy 76 real slots (15 quartic components), then four quark phases."""
    q = np.asarray(c)
    if len(q) == 11:
        q = np.r_[q.real, q.imag[F.IMAG_IDX]]
    if len(q) != 15 or np.any(np.imag(q)):
        raise ValueError("expected 11 complex quartics or 15 real components")
    quark = np.array([yt, rt, yb, rb], complex)
    return np.r_[F.pack(g, *quark.real, Y1, Y2, f, q.real), quark.imag]

def unpack(z):
    if len(z) != 80 or np.iscomplexobj(z):
        raise ValueError("expected 80 real state components")
    g, yt, rt, yb, rb, Y1, Y2, f, c = F.unpack(z[:76])
    y = np.array([yt, rt, yb, rb]) + 1j*z[76:]
    return (g, *y, Y1, Y2, f, c)

def rhs(t, z, return_resid=False):
    """Same MV engine as legacy; not a new independent beta derivation.
    Does not restore neglected first-two-generation quarks or CKM mixing.
    """
    g, yt, rt, yb, rb, Y1, Y2, f, c = unpack(z)
    Y = F.build_Y(Y1, Y2, f, yt, rt, yb, rb)
    b = rge.beta_Y(Y, g, F.casimirs(g))
    T = (b[::2] - 1j*b[1::2])/np.sqrt(2)
    Tc = (b[::2] + 1j*b[1::2])/np.sqrt(2)
    dy1 = Tc[1,F.EC:F.EC+3,F.E:F.E+3].T
    dy2 = Tc[3,F.EC:F.EC+3,F.E:F.E+3].T
    G = T[4,F.NU:F.NU+3,F.E:F.E+3]
    df = (G-G.T)/4
    dy = np.array([T[1,F.TC,F.TL],T[3,F.TC,F.TL],Tc[1,F.BC,F.BL],Tc[3,F.BC,F.BL]])
    Ts, M, pinv = F._quartic_basis(True)
    lam = sum(a*T0 for a,T0 in zip(c,Ts))
    dq = rgeq.quartic_beta(lam,Y,g)
    dc = pinv @ dq.ravel()
    if return_resid:
        reconstructed = F.build_Y(dy1,dy2,df,*dy)
        return dict(quartic=float(np.max(np.abs(M@dc-dq.ravel()))),
                    yukawa=float(np.max(np.abs(reconstructed-b))))
    return pack(g**3*F.BG/(16*np.pi**2),*dy,dy1,dy2,df,dc)

def yukawa_max(z):
    g, yt, rt, yb, rb, Y1, Y2, f, c = unpack(z)
    return max(abs(yt),abs(rt),abs(yb),abs(rb),np.linalg.norm(Y1,2),np.linalg.norm(Y2,2),2*np.linalg.norm(f,2))
