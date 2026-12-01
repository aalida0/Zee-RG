"""Rates of l_j -> l_i nu nubar in the Zee model relative to the Standard Model, with finite charged-lepton masses (V5 P0.3).

Effective Lagrangian from the exchange of the two charged scalars (propagator weights S_D = c^2/m1^2 + s^2/m2^2 for the doublet vertex D, S_f = s^2/m1^2 + c^2/m2^2 for the singlet
vertex y = 2f, S_Df = s c (1/m1^2 - 1/m2^2) for the mixed exchange), integrated out as  L = +(1/M^2) J^dagger J.  Final state nu_x nubar_y (flavour basis; the unitary neutrino rotation drops out of the sums):
  vector LL:   v_xy = delta_xj delta_yi + c_xy,  c_xy = -kappa y_yj y*_xi,  kappa = S_f sqrt2 /(8 G_F)   [c_match = eps|f|^2/2: HG eqs. 3.28-3.33, with y_ji = -y_ij]
  scalar RR:   s_xy = -D_xj D*_yi S_D / (2 sqrt2 G_F)                                                [Krawczyk-Temes: g^S_RR = -m_i m_j tan^2(beta)/M^2 for D = -sqrt2 tb m/v]
  mixed:       lepton-number-violating final states (nu nu or nubar nubar), scalar-type, incoherent with the above (opposite neutrino helicity):
               |s'_xy| = |D_xj y_yi| S_Df/(2 sqrt2 G_F) and |D_yi y_xj|..., every ordered pair counted (a possible symmetry factor 1/2 for identical final neutrinos is not taken: conservative)
Rate / Rate_SM = sum_xy [ |v|^2 f(x) + |s|^2 f(x)/4 + 2 sqrt(x) g(x) Re(v s*) ] / f(x),  x = (m_i/m_j)^2  (f, g: Fetscher-Gerber; verified against the spinor-trace integral of zee/univ_trace.py).
"""
import numpy as np
GF = 1.1663788e-05
M_LEP = np.array([0.51099895e-3, 0.1056583755, 1.77686])


def f_ph(x): return 1 - 8 * x + 8 * x**3 - x**4 - 12 * x**2 * np.log(x) if x > 0 else 1.0
def g_ph(x): return 1 + 9 * x - 9 * x**2 - x**3 + 6 * x * (1 + x) * np.log(x) if x > 0 else 1.0


def couplings(f, Dd, sc):
    """-> (v, s, lnv): v[x, y], s[x, y] for the transition j -> i are built in rate_ratio from these ingredients"""
    c, s = np.cos(sc['phi']), np.sin(sc['phi'])
    SD = c * c / sc['m1']**2 + s * s / sc['m2']**2; Sf = s * s / sc['m1']**2 + c * c / sc['m2']**2; SDf = s * c * (1 / sc['m1']**2 - 1 / sc['m2']**2)
    return SD, Sf, SDf


def rate_ratio(j, i, f, Dd, sc, parts=False):
    """Gamma(l_j -> l_i nu nubar)/Gamma_SM(l_j -> l_i nu nubar) (SM with the same finite-mass phase space)"""
    SD, Sf, SDf = couplings(f, Dd, sc); y = 2 * np.asarray(f, complex); D = np.asarray(Dd, complex)
    x = (M_LEP[i] / M_LEP[j])**2; F, G = f_ph(x), g_ph(x); kap = Sf * np.sqrt(2) / (8 * GF)
    tot = 0.0; lnv = 0.0
    for a in range(3):
        for b in range(3):
            v = (1.0 if (a == j and b == i) else 0.0) - kap * y[b, j] * np.conj(y[a, i])
            s = -D[a, j] * np.conj(D[b, i]) * SD / (2 * np.sqrt(2) * GF)
            tot += abs(v)**2 * F + abs(s)**2 * F / 4 + 2 * np.sqrt(x) * G * np.real(v * np.conj(s))
            lnv += F / 4 * (abs(D[a, j] * y[b, i]) ** 2 + abs(D[b, i] * y[a, j]) ** 2) * (SDf / (2 * np.sqrt(2) * GF)) ** 2
    out = (tot + lnv) / F
    return (out, dict(vv_ss_vs=tot / F, lnv=lnv / F)) if parts else out


def universality_full(f, Dd, sc):
    """rate ratios R_ab for tau->e, tau->mu, mu->e; amplitude ratios g_ab = sqrt(R_ab) and the HFLAV combinations"""
    R = {k: rate_ratio(j, i, f, Dd, sc) for k, (j, i) in {'te': (2, 0), 'tm': (2, 1), 'me': (1, 0)}.items()}
    return R
