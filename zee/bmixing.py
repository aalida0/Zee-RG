"""Delta m_Bs in the Zee model with two charged scalars h_i^+ (V5 P0.2).

Quark couplings are Type-I-like: the charged mass eigenstate h_i^+ couples to quarks through its doublet component
U_{iD} (U_{1D} = cos(phi), U_{2D} = -sin(phi), w_i = U_{iD}^2, sum w_i = 1) with the strength X = tb of the code's convention,
L = (sqrt2 / v) X U_{iD} m_t V_tq tbar P_L q h_i^+ + h.c.  (m_d, m_s, m_b neglected; the singlet does not couple to quarks).

Delta m_Bs / SM = (S_WW + S_WH + S_HH) / S_WW, with the common factor G_F^2 m_t^2 eta_B ... and the hadronic matrix element
cancelling in the ratio.  Normalisation of the three terms: arXiv:0907.5135 Eqs. (22)-(24) (S_WW -> 1 and S_HH -> X^4 for m_t >> M, i.e.
the gaugeless limit) and arXiv:hep-ph/9710245 App. A.

  S_WW(x_tW)             = 1 + 9/(1-x) - 6/(1-x)^2 - 6 x^2 ln x/(1-x)^3             (= 4 S_0(x)/x, Inami-Lim)
  S_WH(x_tH, x_HW, x_tW) = x_tH X^2 [ (2 x_HW - 8) ln x_tH / ((1-x_HW)(1-x_tH)^2)
                                      + 6 x_HW ln x_tW / ((1-x_HW)(1-x_tW)^2) - (8 - 2 x_tW)/((1-x_tW)(1-x_tH)) ]
  S_HH(single mass)      = x_tH X^4 [ (1+x_tH)/(1-x_tH)^2 + 2 x_tH ln x_tH/(1-x_tH)^3 ]

Two charged states.  A W-H_i box carries U_iD^2 = w_i.  The H_i H_j box carries w_i w_j and needs the box with two different scalar masses.
With the chirality structure (tbar P_L q)(qbar P_R t) the top mass only enters through the propagator numerators, and the zero-momentum
integral is  m_t^2 I(m_t^2; a_1, a_2),  I = Int_0^inf dt t^2 / ((t+m^2)^2 (t+a_1)(t+a_2)),  a_i = M_i^2, that is a divided difference,
I = [F(a_1) - F(a_2)]/(a_2 - a_1),  F(a) = -a^2 ln(a/m^2)/(a-m^2)^2 + m^2/(a-m^2)  (the ln Lambda terms cancel).  For a_1 = a_2 it reduces to
the single-mass S_HH above: m_t^2 I(a,a) = x_tH [(1+x)/(1-x)^2 + 2x ln x/(1-x)^3].  S_HH = X^4 sum_ij w_i w_j m_t^2 I(m_t^2; M_i^2, M_j^2).

Acceptance (frozen, V5): the product Delta m_Bs^SM * R must be compatible at 2 sigma with the measurement
(17.765 +- 0.006) ps^-1 (CKM2023 summary, arXiv:2404.03945) for the SM prediction 18.4 (+0.7, -1.2) ps^-1 (arXiv:1909.11087), i.e.
R in [17.765/19.8, 17.765/16.0] = [0.897, 1.110].  The box functions are leading order; the NLO QCD factor of the new-physics part differs from the SM eta_B at the
several-per-cent level of (R-1), which is below the width of this window.
"""
import numpy as np
from . import EXPERIMENT
import mpmath as mp

MT = 163.0            # m_t(m_t), MS-bar, as in the b->s gamma module
MW = 80.379
DMS_EXP, DMS_SM, DMS_SM_UP, DMS_SM_DN = (EXPERIMENT["delta_m_Bs_ps_inv"][k] for k in ("measured", "sm", "sm_up", "sm_down"))
NSIG = 2.0
R_MIN = DMS_EXP / (DMS_SM + NSIG * DMS_SM_UP)
R_MAX = DMS_EXP / (DMS_SM - NSIG * DMS_SM_DN)

_NEAR = 0.08   # |a - m^2|/m^2 or |a1 - a2|/a below which the closed forms lose digits; use high precision


def S_WW(x):
    if abs(x - 1) < 1e-6: x = 1 + 1e-6
    return 1 + 9 / (1 - x) - 6 / (1 - x) ** 2 - 6 * x * x * np.log(x) / (1 - x) ** 3


def _F(a, m2):
    return -a * a * mp.log(a / m2) / (a - m2) ** 2 + m2 / (a - m2)


def _I_mp(m2, a1, a2):
    m2, a1, a2 = mp.mpf(m2), mp.mpf(a1), mp.mpf(a2)
    # nudge exact degeneracies (F is analytic there; the removable singularities are resolved by the working precision)
    if abs(a1 - m2) < mp.mpf(10) ** -12 * m2: a1 = m2 * (1 + mp.mpf(10) ** -12)
    if abs(a2 - m2) < mp.mpf(10) ** -12 * m2: a2 = m2 * (1 + mp.mpf(10) ** -12)
    if abs(a1 - a2) < mp.mpf(10) ** -12 * a1:        # equal masses: -F'(a)
        return -mp.diff(lambda a: _F(a, m2), a1)
    return (_F(a1, m2) - _F(a2, m2)) / (a2 - a1)


def I_box(m2, a1, a2):
    """Int_0^inf dt t^2 / ((t+m2)^2 (t+a1)(t+a2))  [1/GeV^2]"""
    near = (abs(a1 - m2) < _NEAR * m2 or abs(a2 - m2) < _NEAR * m2 or abs(a1 - a2) < _NEAR * 0.05 * max(a1, a2)
            or max(a1, a2) > 1e3 * m2)
    if not near:
        F = lambda a: -a * a * np.log(a / m2) / (a - m2) ** 2 + m2 / (a - m2)
        return (F(a1) - F(a2)) / (a2 - a1)
    with mp.workdps(60):
        return float(_I_mp(m2, a1, a2))


def S_HH_pair(mt, M1, M2):
    """m_t^2 I(m_t^2; M1^2, M2^2) (dimensionless; = single-mass S_HH/X^4 for M1 = M2)"""
    return mt * mt * I_box(mt * mt, M1 * M1, M2 * M2)


def S_WH_single(mt, M, mw=MW):
    """S_WH/X^2 for one scalar of mass M (arXiv:0907.5135 Eq. 24).  The removable singularities at M = m_t and M = M_W are evaluated
    in high precision from the exact mass inputs (forming the ratios in double precision first would lose the cancellation)."""
    with mp.workdps(80):
        mt_, M_, mw_ = mp.mpf(mt), mp.mpf(M), mp.mpf(mw)
        # the poles at x_tH = 1 and x_HW = 1 cancel only because x_HW and x_tH move together with M; resolve a degenerate point by shifting M itself
        if min(abs(mt_ / M_ - 1), abs(M_ / mw_ - 1)) < mp.mpf(10) ** -13: M_ = M_ * (1 + mp.mpf(10) ** -18)
        xtH, xHW, xtW = mt_**2 / M_**2, M_**2 / mw_**2, mt_**2 / mw_**2
        if abs(xtW - 1) < mp.mpf(10) ** -15: xtW = 1 + mp.mpf(10) ** -15
        v = xtH * ((2 * xHW - 8) * mp.log(xtH) / ((1 - xHW) * (1 - xtH) ** 2)
                   + 6 * xHW * mp.log(xtW) / ((1 - xHW) * (1 - xtW) ** 2) - (8 - 2 * xtW) / ((1 - xtW) * (1 - xtH)))
        return float(v)


def dmBs_ratio(tb, phi, m1, m2, parts=False, mt=MT, mw=MW):
    """Delta m_Bs / Delta m_Bs^SM for the two-charged-scalar spectrum; w_1 = cos^2 phi, w_2 = sin^2 phi"""
    w = np.array([np.cos(phi) ** 2, np.sin(phi) ** 2]); M = np.array([m1, m2])
    swh = sum(w[i] * S_WH_single(mt, M[i], mw) for i in range(2)) * tb ** 2
    shh = sum(w[i] * w[j] * S_HH_pair(mt, M[i], M[j]) for i in range(2) for j in range(2)) * tb ** 4
    sww = S_WW(mt * mt / mw ** 2)
    r = 1 + (swh + shh) / sww
    return (r, swh / sww, shh / sww) if parts else r


def dF2_ok(r):
    return bool(R_MIN <= r <= R_MAX)
