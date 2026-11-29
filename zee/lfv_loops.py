"""One-loop functions for the non-dipole LFV amplitudes of mu -> e transitions (V5 P0.4).

Conventions (fixed once, used by zee/lfv_full.py):
  -L = lbar_a Lam_ab P_R l_b S + h.c.,  tree photon vertex -i e Q gamma^mu, tree amplitude M = -e ubar' (Q gamma^mu) u,
  q = p' - p (photon momentum entering the vertex), on-shell massless external leptons.
A loop with internal fermion n (mass m, charge Q_n) and scalar S (mass M, charge Q_S) with Q_l = Q_n + Q_S gives the vertex, in units of the tree
normalisation (Gamma^mu_tree = Q_l gamma^mu),
      Gamma^mu_LL = -(1/16 pi^2) A_in A*_jn { [Q_n F_a(q^2) + Q_S F_b(q^2)] - Q_l F(0) } gamma^mu P_L ,
where the last term is the wave-function (leg) correction fixed by the Ward identity F_a(0) = F_b(0) = F(0) (checked in tests).  The
q^2 gamma^mu coefficient is the slope  sigma = dF/dq^2:
      sigma_a(m^2, M^2) = -(1/3) Int_0^1 dz z^3 [1/D(z) + m^2/(2 D(z)^2)],  D = z m^2 + (1-z) M^2                  (photon on the fermion)
      sigma_b(m^2, M^2) = -(1/6) Int_0^1 dw w^3 / D'(w),                     D' = (1-w) m^2 + w M^2             (photon on the scalar)
(the m^2 term of sigma_a comes from the mass term of the numerator, which survives between P_R ... P_L).  Zero-momentum functions (Z penguin):
      F(m^2; a) = F_b(m^2; a, a),   F_b(m^2; a, b) = -(1/2) [ dT/(a-b) + 1/2 ],  T(a) = A0(a) + m^2 B0(0; m^2, a),
with the dimensionally regularised constants kept (the UV poles cancel in every physical combination, which the tests verify) and  Delta_eps -> 0.
Boxes are UV finite and use I_v = Int dt t^2/((t+m^2)^2 (t+a)(t+b)),  I_s = Int dt t/((t+m^2)^2 (t+a)(t+b)).
"""
import numpy as np
import mpmath as mp
from scipy import integrate


def sigma_a(m2, M2):
    f = lambda z: z**3*(1/(z*m2 + (1 - z)*M2) + m2/(2*(z*m2 + (1 - z)*M2)**2))
    return -(1/3)*integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]


def sigma_b(m2, M2):
    f = lambda w: w**3/((1 - w)*m2 + w*M2)
    return -(1/6)*integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]


def sigma_flip(m2, M2):
    """J = Int_0^1 z^2 dz / (z m^2 + (1-z) M^2): internal-flip (m_n) dipole integral, photon on the fermion"""
    return integrate.quad(lambda z: z*z/(z*m2 + (1 - z)*M2), 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]


def _T(m2, a):
    """finite part of A0(a) + m^2 B0(0; m^2, a) (mu = 1 GeV; the scale cancels in all combinations used)"""
    m2, a = mp.mpf(m2), mp.mpf(a)
    A0 = a*(1 - mp.log(a))
    if m2 == 0: B0 = 1 - mp.log(a)
    elif abs(a - m2) < mp.mpf(10)**-8*m2:     # series in u = (a - m2)/m2: B0 = -ln m2 - u/2 + u^2/6 - u^3/12 + u^4/20
        u = (a - m2)/m2
        B0 = -mp.log(m2) - u/2 + u**2/6 - u**3/12 + u**4/20
    else: B0 = 1 - (a*mp.log(a) - m2*mp.log(m2))/(a - m2)
    return A0 + m2*B0


def F_zero(m2, a, b=None):
    """F_b(m^2; a, b) at zero momentum (b = None: equal masses, F(m^2; a)); finite part, Delta_eps dropped"""
    with mp.workdps(60):
        if b is None or abs(a - b) < 1e-9*a:
            d = mp.diff(lambda x: _T(m2, x), mp.mpf(a))
        else:
            d = (_T(m2, a) - _T(m2, b))/(mp.mpf(a) - mp.mpf(b))
        return float(-(d + mp.mpf(1)/2)/2)


def F_zero_feynman(m2, a):
    """F_a(0) from the Feynman-parameter form 2 Int z dz [ln(D)/2 + 1/2 - m^2/(2D)] (photon/Z on the fermion): must equal F_zero(m2, a)"""
    f = lambda z: z*(0.5*np.log(z*m2 + (1 - z)*a) + 0.5 - m2/(2*(z*m2 + (1 - z)*a)))
    return 2*integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]


def F_zero_feynman_scalar(m2, a):
    """F_b(0) from 2 Int w dw ln((1-w) m^2 + w a)/2"""
    f = lambda w: w*0.5*np.log((1 - w)*m2 + w*a)
    return 2*integrate.quad(f, 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]


def I_v(m2, a, b):
    """Int_0^inf dt t^2/((t+m2)^2 (t+a)(t+b)), the box with k-slash x k-slash numerators; the same function as m_t^2 I of the Delta F=2 H^+H^+ box"""
    if m2 == 0:                       # massless fermion (neutrino): Int dt/((t+a)(t+b))
        return 1/a if abs(a - b) < 1e-12*a else float(np.log(a/b)/(a - b))
    from . import bmixing as B
    return B.I_box(m2, a, b)


def I_s(m2, a, b):
    """Int_0^inf dt t/((t+m2)^2 (t+a)(t+b)), the box with mass insertions on both fermion lines (m2 > 0)"""
    with mp.workdps(40):
        f = lambda t: t/((t + m2)**2*(t + a)*(t + b))
        return float(mp.quad(f, [0, m2, a, b, 10*max(a, b), mp.inf]))


def _I4_quad(p, m1, m2, a, b):
    with mp.workdps(40):
        f = lambda t: t**p/((t + m1)*(t + m2)*(t + a)*(t + b))
        pts = sorted({mp.mpf(0)} | {mp.mpf(x) for x in (m1, m2, a, b) if x > 0})
        pts = pts + [10*max(pts), mp.inf]
        return float(mp.quad(f, pts))


def _series_pow(d, k, order):
    """Taylor coefficients in s of (d+s)^(-k), up to s^order (mpf)"""
    out = []; c = d**(-k)
    for j in range(order + 1):
        out.append(c)
        c = c*(-(k + j))/((j + 1)*d)
    return out


def _series_mul(u, v, order):
    return [sum(u[i]*v[n - i] for i in range(n + 1)) for n in range(order + 1)]


def I4(p, m1, m2, a, b):
    """General box integral Int_0^inf dt t^p / ((t+m1)(t+m2)(t+a)(t+b)), p = 2 (vector, k-slash k-slash) or p = 1 (scalar, m_1 m_2);
    all arguments are squared masses; m1, m2 may be zero (massless neutrino).  Equal to I_v / I_s for m1 = m2.
    Closed form: partial fractions with the exact multiplicity of coinciding poles (Taylor coefficients of the regular factor at each pole), 100 digits;
    Int dt/(t+c) terms give -A ln c and Int dt/(t+c)^k = c^(1-k)/(k-1).  Quadrature (I4_quad) is kept only as the reference and for the divergent case q<0."""
    xs = [x for x in (m1, m2, a, b) if x > 0]
    n0 = 4 - len(xs); q = p - n0
    if q < 0: return _I4_quad(p, m1, m2, a, b)
    with mp.workdps(100):
        mult = {}
        for x in xs: mult[x] = mult.get(x, 0) + 1
        tot = mp.mpf(0)
        for c, m in mult.items():
            c = mp.mpf(c)
            g = [mp.binomial(q, j)*(-c)**(q - j) if j <= q else mp.mpf(0) for j in range(m)]       # t^q = (s-c)^q, s = t + c
            for c2, m2_ in mult.items():
                if c2 != c: g = _series_mul(g, _series_pow(mp.mpf(c2) - c, m2_, m - 1), m - 1)
            tot += -g[m - 1]*mp.log(c)                   # k = 1 coefficient is g[m-1]
            for k in range(2, m + 1): tot += g[m - k]*c**(1 - k)/(k - 1)
        return float(tot)


I4_quad = _I4_quad


def F_m(m2, a):
    """mass-insertion part of the zero-momentum fermion-line function: F_m = -m^2 Int_0^1 z dz / D(z), D = z m^2 + (1-z) a (F = F_k + F_m)"""
    if m2 == 0: return 0.0
    return -m2*integrate.quad(lambda z: z/(z*m2 + (1 - z)*a), 0, 1, epsabs=0, epsrel=1e-12, limit=200)[0]
