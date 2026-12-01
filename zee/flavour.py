"""B -> X_s gamma from the charged scalars (type-I-like quark sector, LO functions of Ciuchini et al. hep-ph/9710335)
with Misiak-Steinhauser 1702.04571: BR x 1e4 = 3.36 - 8.22 C7 - 1.99 C8 at mu0 = 160 GeV."""
import numpy as np
from . import EXPERIMENT
MT160 = 163.0
BSG_EXP, BSG_ERR_EXP, BSG_ERR_TH = (EXPERIMENT["b_to_s_gamma_1e4"][k] for k in ("mean", "experimental_sigma", "theory_sigma"))     # HFLAV average x 1e4, theory error
BSG_NSIGMA = 2.0


def _F7_1(y): return y*(7 - 5*y - 8*y**2)/(24*(y - 1)**3) + y**2*(3*y - 2)/(4*(y - 1)**4)*np.log(y)
def _F7_2(y): return y*(3 - 5*y)/(12*(y - 1)**2) + y*(3*y - 2)/(6*(y - 1)**3)*np.log(y)
def _F8_1(y): return y*(2 + 5*y - y**2)/(8*(y - 1)**3) - 3*y**2/(4*(y - 1)**4)*np.log(y)
def _F8_2(y): return y*(3 - y)/(4*(y - 1)**2) - y/(2*(y - 1)**3)*np.log(y)
_NEAR = 2e-2     # |y-1| below which the closed forms lose all digits (terms of order (y-1)^-4 cancel): evaluated in 40-digit arithmetic, limits at y=1: -5/48, -7/36, -1/16, -1/6


def _stable(f):
    def g(y):
        if abs(y - 1.0) >= _NEAR: return f(y)
        import mpmath as mp
        mp.mp.dps = 80; d = float(y) - 1.0
        if abs(d) < 1e-9: d = 1e-9          # the functions are analytic at y = 1: moving by 1e-9 changes them at the 1e-9 level
        return float(_mpf(f, mp.mpf(1) + mp.mpf(d)))
    return g


def _mpf(f, y):
    import mpmath as mp
    L = mp.log(y)
    if f is _F7_1: return y*(7 - 5*y - 8*y**2)/(24*(y - 1)**3) + y**2*(3*y - 2)/(4*(y - 1)**4)*L
    if f is _F7_2: return y*(3 - 5*y)/(12*(y - 1)**2) + y*(3*y - 2)/(6*(y - 1)**3)*L
    if f is _F8_1: return y*(2 + 5*y - y**2)/(8*(y - 1)**3) - 3*y**2/(4*(y - 1)**4)*L
    return y*(3 - y)/(4*(y - 1)**2) - y/(2*(y - 1)**3)*L


F7_1, F7_2, F8_1, F8_2 = (_stable(f) for f in (_F7_1, _F7_2, _F8_1, _F8_2))


def bsg_C78(sc):
    """charged-scalar shifts (Delta C7, Delta C8) at mu_0 = 160 GeV: tb^2 sum_i w_i [F^(1)/3 - F^(2)], w_i = U_{iD}^2 (U_{1D} = cos phi, U_{2D} = -sin phi, sum_i w_i = 1)"""
    tb = sc['tb']; C7 = C8 = 0.0
    for w, m in ((np.cos(sc['phi'])**2, sc['m1']), (np.sin(sc['phi'])**2, sc['m2'])):
        y = MT160**2/m**2
        C7 += tb**2*w*(F7_1(y)/3 - F7_2(y)); C8 += tb**2*w*(F8_1(y)/3 - F8_2(y))
    return C7, C8


BSG_LINEAR_MAX = 0.1     # the linearised BR = 3.36 - 8.22 C7 - 1.99 C8 neglects terms ~ (Delta C7 / C7_SM)^2 with C7_SM(160) ~ -0.3: |Delta C7|, |Delta C8| <= 0.1 keeps them below ~15% of the linear term


def bsg_linear_ok(sc):
    C7, C8 = bsg_C78(sc); return bool(abs(C7) <= BSG_LINEAR_MAX and abs(C8) <= BSG_LINEAR_MAX)


def bsg_e4(sc):
    C7, C8 = bsg_C78(sc)
    return 3.36 - 8.22*C7 - 1.99*C8


def bsg_pull(sc):
    return (bsg_e4(sc) - BSG_EXP)/np.hypot(BSG_ERR_EXP, BSG_ERR_TH)
