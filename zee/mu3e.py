"""mu -> e e e by explicit spinor amplitudes and Dalitz integration (V5 P0.4), independent of the Kuno-Okada closed formulae.

Amplitude for mu(p) -> e^-(p1) e^-(p2) e^+(p3) from  L_eff = sum C (ebar G1 mu)(ebar G2 e)  (vector, scalar) plus the photon-exchange dipole
   M_dip = e^2 m_mu [ubar(p1) i sigma^{ab} q_b (A_L P_L + A_R P_R) u_mu][ubar(p2) gamma_a v(p3)] / q^2 ,  q = p1 - p = -(p2 + p3),
(derived from  M3 = -e Q_e M^a [ubar gamma_a v]/q^2 with M^a = e m ubar i sigma^{ab} q_b A u, q = p' - p the incoming photon momentum),
and antisymmetrised in the two electrons: M = M(p1, p2) - M(p2, p1).  Br = Gamma / (G_F^2 m_mu^5/192 pi^3).
Finite m_e is kept (it regulates the dipole logarithm).  Three-body phase space: dGamma = |Mbar|^2 ds13 ds23 / ((2 pi)^3 32 m_mu^3), identical-particle factor 1/2.
"""
import numpy as np
from .observables import M_LEP, ALPHA, GF

MMU, ME = float(M_LEP[1]), float(M_LEP[0])
I2 = np.eye(2); Z2 = np.zeros((2, 2))
SIG = [np.array([[0, 1], [1, 0]], complex), np.array([[0, -1j], [1j, 0]]), np.array([[1, 0], [0, -1]], complex)]
G0 = np.block([[I2, Z2], [Z2, -I2]]).astype(complex)
GAM = [G0] + [np.block([[Z2, s], [-s, Z2]]).astype(complex) for s in SIG]       # gamma^0..3 (Dirac rep)
G5 = np.block([[Z2, I2], [I2, Z2]]).astype(complex)
PL, PR = (np.eye(4) - G5)/2, (np.eye(4) + G5)/2
PROJ = {"L": PL, "R": PR}
METRIC = np.array([1.0, -1, -1, -1])
SIGMA = [[0.5j*(GAM[a] @ GAM[b] - GAM[b] @ GAM[a]) for b in range(4)] for a in range(4)]   # sigma^{ab}


def _chi():
    return [np.array([1, 0], complex), np.array([0, 1], complex)]


def spinors(p, m):
    """u[n, s, 4], v[n, s, 4] for momenta p[n, 4] = (E, px, py, pz)."""
    E, px, py, pz = p.T
    sp = np.einsum("ni,ijk->njk", p[:, 1:], np.array(SIG))                       # sigma . p, [n, 2, 2]
    N = np.sqrt(E + m)
    u = np.zeros((len(E), 2, 4), complex); v = np.zeros_like(u)
    for s, chi in enumerate(_chi()):
        u[:, s, :2] = N[:, None]*chi
        u[:, s, 2:] = np.einsum("nij,j->ni", sp, chi)/N[:, None]
        v[:, s, :2] = np.einsum("nij,j->ni", sp, chi)/N[:, None]
        v[:, s, 2:] = N[:, None]*chi
    return u, v


def bar(u):
    return np.einsum("nsi,ij->nsj", u.conj(), G0)


def bil(ub, G, u):
    """[n, s_out, s_in] = ubar G u ;  G a 4x4 matrix or an [n,4,4] stack"""
    if G.ndim == 2: return np.einsum("nsi,ij,ntj->nst", ub, G, u)
    return np.einsum("nsi,nij,ntj->nst", ub, G, u)


def kinematics(s13, s23, mu=MMU, m=ME):
    """rest-frame four-momenta for arrays of (s13, s23)"""
    s12 = mu**2 + 3*m**2 - s13 - s23
    E1 = (mu**2 + m**2 - s23)/(2*mu); E2 = (mu**2 + m**2 - s13)/(2*mu); E3 = (mu**2 + m**2 - s12)/(2*mu)
    k1, k2 = np.sqrt(E1**2 - m**2), np.sqrt(E2**2 - m**2)
    c12 = (2*E1*E2 - (s12 - 2*m**2))/(2*k1*k2)
    sn = np.sqrt(np.clip(1 - c12**2, 0, None))
    p1 = np.stack([E1, 0*E1, 0*E1, k1], 1)
    p2 = np.stack([E2, k2*sn, 0*E2, k2*c12], 1)
    p3 = np.stack([E3, -k2*sn, 0*E3, -k1 - k2*c12], 1)
    return p1, p2, p3


def _direct(ua_b, ub_b, v3, um, pa, pb, p3, CV, CS, AL, AR, mu, e2):
    """tensor [n, s_mu, s_a, s_b, s_3]: first bilinear carries electron a (from the mu vertex), second electron b with the positron"""
    n = len(ua_b)
    T = np.zeros((n, 2, 2, 2, 2), complex)
    for (X, Y), c in CV.items():
        if c == 0: continue
        for al in range(4):
            B1 = bil(ua_b, GAM[al] @ PROJ[X], um)                      # [n, s_a, s_mu]
            B2 = bil(ub_b, METRIC[al]*GAM[al] @ PROJ[Y], v3)           # [n, s_b, s_3]
            T += c*np.einsum("nas,nbt->nsabt", B1, B2)
    for (X, Y), c in CS.items():
        if c == 0: continue
        B1 = bil(ua_b, PROJ[X], um); B2 = bil(ub_b, PROJ[Y], v3)
        T += c*np.einsum("nas,nbt->nsabt", B1, B2)
    if AL != 0 or AR != 0:
        q = -(pb + p3)                                               # incoming photon momentum at the mu vertex, q = p_a - p_mu
        q2 = q[:, 0]**2 - (q[:, 1:]**2).sum(1)
        ql = q*METRIC[None, :]                                       # q_b
        ch = AL*PL + AR*PR
        for al in range(4):
            S = sum(1j*ql[:, b][:, None, None]*SIGMA[al][b][None] for b in range(4))   # [n,4,4] = i sigma^{al b} q_b
            B1 = bil(ua_b, S @ ch, um)*mu
            B2 = bil(ub_b, METRIC[al]*GAM[al], v3)
            T += e2*np.einsum("nas,nbt->nsabt", B1, B2/q2[:, None, None])
    return T


def amplitude2(p1, p2, p3, CV, CS, AL=0.0, AR=0.0, mu=MMU, m=ME, e2=4*np.pi*ALPHA):
    """|M|^2 summed over final spins and averaged over the mu spin, with M = M(p1,p2) - M(p2,p1)."""
    n = len(p1)
    pm = np.zeros((n, 4)); pm[:, 0] = mu
    um = spinors(pm, mu)[0]
    u1, _ = spinors(p1, m); u2, _ = spinors(p2, m); v3 = spinors(p3, m)[1]
    u1b, u2b = bar(u1), bar(u2)
    T12 = _direct(u1b, u2b, v3, um, p1, p2, p3, CV, CS, AL, AR, mu, e2)
    T21 = _direct(u2b, u1b, v3, um, p2, p1, p3, CV, CS, AL, AR, mu, e2).transpose(0, 1, 3, 2, 4)
    T = T12 - T21
    return (np.abs(T)**2).sum(axis=(1, 2, 3, 4))/2


def _panels(lo, hi, n_per=10, depth=10):
    """composite Gauss-Legendre nodes on [lo, hi], geometric refinement towards both ends"""
    w = hi - lo
    e = np.concatenate([[0.0], 10.0**np.arange(-depth, -0.5, 1.0), [0.5]])
    e = np.unique(np.concatenate([e, 1 - e]))
    g, wg = np.polynomial.legendre.leggauss(n_per)
    xs = np.concatenate([0.5*(b - a)*g + 0.5*(a + b) for a, b in zip(e[:-1], e[1:])])
    ws = np.concatenate([0.5*(b - a)*wg for a, b in zip(e[:-1], e[1:])])
    return lo + w*xs, w*ws


def width_direct(CV, CS, AL=0.0, AR=0.0, mu=MMU, m=ME, n_per=8, depth=10):
    """Gamma(mu -> eee) in GeV by direct Dalitz integration of the full spinor sum (reference; the production path is width via the Gram matrix)"""
    s23, w23 = _panels(4*m**2, (mu - m)**2, n_per, depth)
    G = 0.0
    for s23_, w_ in zip(s23, w23):
        E2s = np.sqrt(s23_)/2
        E1s = (mu**2 - s23_ - m**2)/(2*np.sqrt(s23_))
        p2s, p1s = np.sqrt(max(E2s**2 - m**2, 0)), np.sqrt(max(E1s**2 - m**2, 0))
        lo, hi = (E1s + E2s)**2 - (p1s + p2s)**2, (E1s + E2s)**2 - (p1s - p2s)**2
        s13, w13 = _panels(lo, hi, n_per, depth)
        p1, p2, p3 = kinematics(s13, np.full_like(s13, s23_), mu, m)
        a2 = amplitude2(p1, p2, p3, CV, CS, AL, AR, mu, m)
        G += w_*np.sum(w13*a2)
    return G/((2*np.pi)**3*32*mu**3)/2                                    # 1/2: identical electrons (full Dalitz region)


_KEYS = [("V", X, Y) for X in "LR" for Y in "LR"] + [("S", X, Y) for X in "LR" for Y in "LR"] + [("D", "L", ""), ("D", "R", "")]
_GRAM = {}


def _basis_coeffs(k):
    t, X, Y = _KEYS[k]
    if t == "V": return {(X, Y): 1.0}, {}, 0.0, 0.0
    if t == "S": return {}, {(X, Y): 1.0}, 0.0, 0.0
    return {}, {}, (1.0 if X == "L" else 0.0), (1.0 if X == "R" else 0.0)


def _amp_tensor(p1, p2, p3, CV, CS, AL, AR, mu, m, e2=4*np.pi*ALPHA):
    n = len(p1)
    pm = np.zeros((n, 4)); pm[:, 0] = mu
    um = spinors(pm, mu)[0]
    u1, _ = spinors(p1, m); u2, _ = spinors(p2, m); v3 = spinors(p3, m)[1]
    u1b, u2b = bar(u1), bar(u2)
    T12 = _direct(u1b, u2b, v3, um, p1, p2, p3, CV, CS, AL, AR, mu, e2)
    T21 = _direct(u2b, u1b, v3, um, p2, p1, p3, CV, CS, AL, AR, mu, e2).transpose(0, 1, 3, 2, 4)
    return T12 - T21


def gram(mu=MMU, m=ME, n_per=8, depth=10):
    """Coupling-independent Gram matrix G_kl = Int dPS Sum_spins T_k T_l^* over the ten basis amplitudes (4 vector, 4 scalar, 2 dipole coefficients);
    the width is c^dagger G c / (...) because the amplitude is linear in the coefficients.  Cached in memory and on disk."""
    key = (mu, m, n_per, depth)
    if key in _GRAM: return _GRAM[key]
    import os
    fn = os.path.join(os.path.dirname(__file__), "_mu3e_gram_%d_%d.npy" % (n_per, depth))
    if os.path.exists(fn):
        d = np.load(fn, allow_pickle=True).item()
        if d["mu"] == mu and d["m"] == m:
            _GRAM[key] = d["G"]; return d["G"]
    K = len(_KEYS); G = np.zeros((K, K), complex)
    s23, w23 = _panels(4*m**2, (mu - m)**2, n_per, depth)
    for s23_, w_ in zip(s23, w23):
        E2s = np.sqrt(s23_)/2
        E1s = (mu**2 - s23_ - m**2)/(2*np.sqrt(s23_))
        p2s, p1s = np.sqrt(max(E2s**2 - m**2, 0)), np.sqrt(max(E1s**2 - m**2, 0))
        lo, hi = (E1s + E2s)**2 - (p1s + p2s)**2, (E1s + E2s)**2 - (p1s - p2s)**2
        s13, w13 = _panels(lo, hi, n_per, depth)
        p1, p2, p3 = kinematics(s13, np.full_like(s13, s23_), mu, m)
        Ts = np.stack([_amp_tensor(p1, p2, p3, *_basis_coeffs(k), mu, m).reshape(len(s13), -1) for k in range(K)])   # [K, n, 16]
        G += w_*np.einsum("n,knx,lnx->kl", w13, Ts, Ts.conj())
    G = G/((2*np.pi)**3*32*mu**3)/2/2                                  # 1/2 identical electrons, 1/2 average over the mu spin (as in amplitude2)
    try: np.save(fn, {"mu": mu, "m": m, "G": G}, allow_pickle=True)
    except OSError: pass
    _GRAM[key] = G
    return G


def width(CV, CS, AL=0.0, AR=0.0, mu=MMU, m=ME, n_per=8, depth=10):
    """Gamma(mu -> eee) in GeV, from the cached Gram matrix"""
    c = np.array([CV.get((k[1], k[2]), 0.0) if k[0] == "V" else CS.get((k[1], k[2]), 0.0) if k[0] == "S" else (AL if k[1] == "L" else AR) for k in _KEYS], complex)
    G = gram(mu, m, n_per, depth)
    return float(np.real(np.einsum("k,kl,l->", c, G, c.conj())))



def br(CV, CS, AL=0.0, AR=0.0, **kw):
    return width(CV, CS, AL, AR, **kw)/(GF**2*MMU**5/(192*np.pi**3))
