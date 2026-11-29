"""Independent numerical check of  l_j -> l_i nu_x nubar_y  with a vector (V-A) and a scalar operator in the charge-retention form
    L = -(4 G_F / sqrt2) [ v (lbar_i gamma^mu P_L nu_y)(nubar_x gamma_mu P_L l_j) + s (lbar_i P_L nu_y)(nubar_x P_R l_j) ]
(v = 1 and s = 0 is the Standard Model, s = g^S_RR of the Michel parametrisation).  The spin-summed squared matrix element is built from explicit Dirac matrices (traces), the Dalitz integral
by Gauss-Legendre quadrature; nothing is shared with the analytic Michel/Fetscher-Gerber formula of zee/univ_full.py against which it is tested.  Units m_j = 1."""
import numpy as np
g0 = np.diag([1, 1, -1, -1]).astype(complex)
_s = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
gam = [g0] + [np.block([[np.zeros((2, 2)), s], [-s, np.zeros((2, 2))]]) for s in _s]
g5 = np.block([[np.zeros((2, 2)), np.eye(2)], [np.eye(2), np.zeros((2, 2))]]).astype(complex)
PR, PL = (np.eye(4) + g5) / 2, (np.eye(4) - g5) / 2
ETA = np.diag([1., -1, -1, -1])
def slash(p): return sum(ETA[m, m] * p[m] * gam[m] for m in range(4))
def bar(G): return g0 @ G.conj().T @ g0


def msq(pj, pl, kx, ky, mj, ml, v, s):
    """sum over all spins of |v M_V + s M_S|^2 / (4 G_F^2 / 2)^... (common factor dropped), averaged over the initial spin"""
    terms = [(v, [gam[m] @ PL for m in range(4)], [gam[m] @ PL for m in range(4)]), (s, [PL], [PR])]   # (coeff, Gamma1 list [l-bar ... nu_y], Gamma2 list [nu_x-bar ... l_j])
    Pl, Pj = slash(pl) + ml * np.eye(4), slash(pj) + mj * np.eye(4); Ky, Kx = slash(ky), slash(kx); tot = 0.0
    for c, G1, G2 in terms:
        for c2, H1, H2 in terms:
            if len(G1) != len(H1):
                continue                                                      # V-S cross terms are done below
            for m in range(len(G1)):
                for n in range(len(H1)):
                    if len(G1) == 4 and ETA[m, m] * ETA[n, n] != 0 and False: pass
                    t1 = np.trace(Pl @ G1[m] @ Ky @ bar(H1[n])); t2 = np.trace(Kx @ G2[m] @ Pj @ bar(H2[n]))
                    w = (ETA[m, m] * ETA[n, n]) if len(G1) == 4 else 1.0         # lower-index metric for the contracted vector index
                    if len(G1) == 4 and m != n: pass
                    tot += c * np.conj(c2) * w * t1 * t2
    # V-S interference: sum_mu [lbar gamma^mu PL nu][nubar gamma_mu PL l] x conj([lbar PL nu][nubar PR l])
    for (c, G1, G2, c2, H1, H2, sw) in ((v, [gam[m] @ PL for m in range(4)], [gam[m] @ PL for m in range(4)], s, [PL], [PR], 1), (s, [PL], [PR], v, [gam[m] @ PL for m in range(4)], [gam[m] @ PL for m in range(4)], 2)):
        for m in range(len(G1)):
            for n in range(len(H1)):
                tot += c * np.conj(c2) * (ETA[m, m] if len(G1) == 4 else ETA[n, n]) * np.trace(Pl @ G1[m] @ Ky @ bar(H1[n])) * np.trace(Kx @ G2[m] @ Pj @ bar(H2[n]))
    return tot / 2.0


def rate(x, v, s, n=24):
    """Gamma / Gamma_0 with Gamma_0 the massless SM rate, m_j = 1, m_l^2 = x; flat Dalitz measure dE_l dE_y"""
    ml = np.sqrt(x); mj = 1.0
    xs, ws = np.polynomial.legendre.leggauss(n); xs, ws = 0.5 * (xs + 1), 0.5 * ws
    El_lo, El_hi = ml, 0.5 * (1 + x); tot = 0.0
    for a, wa in zip(xs, ws):
        El = El_lo + (El_hi - El_lo) * a; p = np.sqrt(max(El**2 - x, 0)); A = (1 - El)**2 - p**2
        y_lo, y_hi = A / (2 * (1 - El + p)), A / (2 * (1 - El - p))
        for b, wb in zip(xs, ws):
            Ey = y_lo + (y_hi - y_lo) * b; Ex = 1 - El - Ey
            if Ex <= 0: continue
            cs = (Ex**2 - p**2 - Ey**2) / (2 * p * Ey) if p > 0 and Ey > 0 else 1.0
            cs = np.clip(cs, -1, 1); sn = np.sqrt(1 - cs**2)
            pl = np.array([El, 0, 0, p]); ky = Ey * np.array([1, sn, 0, cs])
            kx3 = -(pl[1:] + ky[1:]); kx = np.array([Ex, *kx3])
            tot += wa * wb * (El_hi - El_lo) * (y_hi - y_lo) * msq(np.array([1.0, 0, 0, 0]), pl, kx, ky, mj, ml, v, s).real
    return tot
