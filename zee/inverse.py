"""Texture-compatible inversion of the leading-order Zee neutrino mass matrix (HG eqs. 2.30-2.31) for the texture of zee.hgmodel.unpack.

M = A (f X + X^T f^T),  X = E^2 - c E Y,  A = s2phi tb ln(m2^2/m1^2)/(8 sqrt2 pi^2 v),  c = v/(sqrt2 sin beta),  f = [[0,0,a],[0,0,b],[-a,-b,0]].
With Y_{ee}=Y_{emu}=Y_{mue}=Y_{mumu}=0 the entries of M are
  M_ee = 2A a X_te,  M_mm = 2A b X_tm,  M_em = A (a X_tm + b X_te),  M_et = A a (X_tt - m_e^2),  M_mt = A b (X_tt - m_mu^2),
  M_tt = 2A c (a m_e Y_et + b m_mu Y_mt)           (t = tau, m = mu, e = e)
so that a target M is reproduced only if  b^2 M_ee - 2 a b M_em + a^2 M_mm = 0  (f v = 0 for v = (b,-a,0)): the two roots r = a/b of this quadratic
fix the ratio, b follows from M_et/(A a) - M_mt/(A b) = m_mu^2 - m_e^2, and Y_tt, Y_te, Y_tm follow.  Y_et and Y_mt satisfy one complex equation
(M_tt): Y_et (real after rephasing) is the one free real parameter.  Lepton rephasing L_i, E_i -> e^{-i phi_i}: f_ij -> e^{i(phi_i+phi_j)} f_ij,
M_ij -> e^{i(phi_i+phi_j)} M_ij, Y_kj -> e^{i(phi_j-phi_k)} Y_kj; it is used to make a, b real and Y_et real, as in hgmodel.unpack.
The target M is any complex symmetric matrix in the charged-lepton mass basis (phases included); the output is rephased accordingly."""
import numpy as np
from . import neutrino as N

M_E, M_MU, M_TAU = 0.51099895e-3, 0.1056583755, 1.77686


def AC(tb, m1, m2, mu, v=N.V_EW):
    sb = tb/np.sqrt(1.0 + tb**2)
    s2 = N.s2phi_from(m1, m2, mu, v)
    return s2*tb/(8.0*np.sqrt(2.0)*np.pi**2*v)*np.log(m2**2/m1**2), v/(np.sqrt(2.0)*sb)


def roots(M):
    """r = a/b from M_ee - 2 r M_em + r^2 M_mm = 0."""
    A_, B_, C_ = M[1, 1], -2*M[0, 1], M[0, 0]
    d = np.sqrt(B_**2 - 4*A_*C_ + 0j)
    return [(-B_ + d)/(2*A_), (-B_ - d)/(2*A_)]


def reconstruct(M, tb, m1, m2, mu, root=0, y_et=0.0, m_lep=(M_E, M_MU, M_TAU)):
    """Return (x11, ok, M_rephased) with x11 = [a, b, Y_et, Re/Im Y_tt, Re/Im Y_tm, Re/Im Y_te, Re/Im Y_mt] (hgmodel.unpack order) reproducing M.
    y_et: the free real value of Y_et after rephasing."""
    me, mm, mt = m_lep
    A, c = AC(tb, m1, m2, mu)
    r = roots(M)[root]
    D = mm**2 - me**2
    b = (M[0, 2]/r - M[1, 2])/(A*D); a = r*b                          # complex, before rephasing
    Xtt = M[0, 2]/(A*a) + me**2
    Xte = M[0, 0]/(2*A*a); Xtm = M[1, 1]/(2*A*b)
    Ytt = (mt**2 - Xtt)/(c*mt); Yte = -Xte/(c*mt); Ytm = -Xtm/(c*mt)
    pa, pb = np.exp(-1j*np.angle(a)), np.exp(-1j*np.angle(b))          # rephasing: phi_e = -arg a, phi_mu = -arg b, phi_tau = 0
    ph = np.array([-np.angle(a), -np.angle(b), 0.0])
    # Y_et (unprimed) has the phase that makes the primed one real: Y'_et = e^{i(phi_t-phi_e)} Y_et = e^{i arg a} Y_et
    Yet = y_et*np.exp(-1j*np.angle(a))
    Ymt = (M[2, 2]/(2*A*c) - a*me*Yet)/(b*mm)
    Y = np.zeros((3, 3), complex); Y[0, 2], Y[2, 2], Y[2, 1], Y[2, 0], Y[1, 2] = Yet, Ytt, Ytm, Yte, Ymt
    Yp = Y*np.exp(1j*(ph[None, :] - ph[:, None]))
    ap, bp = abs(a)*np.sign(np.real(a*np.exp(1j*(ph[0]))) or 1.0), abs(b)
    ap = (a*np.exp(1j*(ph[0] + ph[2]))).real; bp = (b*np.exp(1j*(ph[1] + ph[2]))).real
    x = [ap, bp, Yp[0, 2].real, Yp[2, 2].real, Yp[2, 2].imag, Yp[2, 1].real, Yp[2, 1].imag, Yp[2, 0].real, Yp[2, 0].imag, Yp[1, 2].real, Yp[1, 2].imag]
    Mp = np.exp(1j*(ph[:, None] + ph[None, :]))*M                         # the rephased target that x reproduces
    return np.array(x), bool(abs(Yp[0, 2].imag) < 1e-9*max(1.0, abs(Yp[0, 2]))), Mp


def forward(x11, tb, m1, m2, mu, m_lep=(M_E, M_MU, M_TAU)):
    f = np.zeros((3, 3), complex); f[0, 2], f[1, 2] = x11[0], x11[1]; f -= f.T
    Y = np.zeros((3, 3), complex)
    Y[0, 2] = x11[2]; Y[2, 2] = x11[3] + 1j*x11[4]; Y[2, 1] = x11[5] + 1j*x11[6]; Y[2, 0] = x11[7] + 1j*x11[8]; Y[1, 2] = x11[9] + 1j*x11[10]
    return N.mnu_hg_leading(f, np.array(m_lep), Y, tb, m1, m2, mu)
