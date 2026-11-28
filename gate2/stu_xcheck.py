"""Independent cross-check of the physical-scalar part of S, T, U (V14 P0).  Method (an independent coupling-based implementation: no loop function or coupling expression is taken from zee/stu.py, but the electroweak constants and the quadrature nodes are imported from it, so it is independent in algebraic construction and not entirely numerically): the ten real components of (Phi_1, Phi_2, S^+) are rotated to the mass basis,
the SU(2)xU(1) generators T1, T3, Q are written as real antisymmetric matrices a^X, and the bubble and seagull scalar loops of the gauge-boson two-point functions are summed numerically,
    Pi_XY(q^2) = (1/16 pi^2) [ -2 sum_{r,s} a^X_rs a^Y_rs B22(q^2; m_r^2, m_s^2) + sum_r sum_s a^X_sr a^Y_sr A0(m_r^2) ],        (r, s over the physical states; the Goldstone loops excluded)
with B22 = (Delta+1)(a+b-q^2/3)/4 - (1/2) int dx X ln X,  A0 = m^2 (Delta+1-ln m^2).  Overall normalisation and sign fixed by the Ward identity Pi_QQ(0)=0 (relative bubble/seagull weights) and by
the inert-doublet T = [F(m+,mH)+F(m+,mA)-F(mH,mA)]/(16 pi^2 alpha v^2) (overall sign).  The conventions of S, S+U are those of zee/stu.py (q^2 = M_Z^2 resp. M_W^2 finite differences):
    S = 16 pi [ (Pi_33-Pi_3Q)(MZ^2) - (...)(0) ]/MZ^2 ,  S+U = 16 pi [ (Pi_11-Pi_3Q)(MW^2) - (...)(0) ]/MW^2 ,  T = (4/(alpha v^2)) [Pi_11(0) - Pi_33(0)].
Compared with zee.stu.stu(..., vvphi=False), i.e. without the terms that carry a gauge-boson mass (gauge-boson/Goldstone loops proportional to c_{b-a}^2): see tests/test_stu_xcheck.py."""
import numpy as np, sys, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT]
from zee import stu as T
MW, MZ, V, AL = T.MW, T.MZ, T.V, T.ALPHA_MZ
_X, _W = T._X, T._W


def B22(q2, a, b, D=0.0):
    X = a * _X + b * (1 - _X) - q2 * _X * (1 - _X); return 0.25 * (D + 1) * (a + b - q2 / 3) - 0.5 * float(np.sum(_W * X * np.log(X)))


def A0(m2, D=0.0): return m2 * (D + 1 - np.log(m2))


def generators():
    """5 complex fields psi = (G+, phi0_1, H+, phi0_2, S+): T1, T3, Q as 5x5 hermitian matrices."""
    s1 = np.array([[0, .5], [.5, 0]]); s3 = np.diag([.5, -.5]); Z2 = np.zeros((2, 2)); T1 = np.zeros((5, 5)); T3 = np.zeros((5, 5)); Y = np.diag([.5, .5, .5, .5, 1.0])
    for k in (0, 2): T1[k:k + 2, k:k + 2] = s1; T3[k:k + 2, k:k + 2] = s3
    return T1, T3, T3 + Y


def real_rep(Tm):
    A, B = Tm.imag, Tm.real; return np.block([[A, B], [-B, A]])      # D psi = d psi - i g A T psi with psi = (u + i w)/sqrt2


def mass_basis(phi, c_ba):
    s_ba = np.sqrt(1 - c_ba**2); cp, sp = np.cos(phi), np.sin(phi)
    e = lambda i: np.eye(10)[i]; u = lambda i: e(i); w = lambda i: e(5 + i)
    h = s_ba * u(1) + c_ba * u(3); H = c_ba * u(1) - s_ba * u(3); A = w(3)
    h1u = cp * u(2) + sp * u(4); h1w = cp * w(2) + sp * w(4); h2u = -sp * u(2) + cp * u(4); h2w = -sp * w(2) + cp * w(4)
    return np.array([h, H, A, h1u, h1w, h2u, h2w]).T                  # gauge-basis columns of the 7 physical states


def stu_indep(m1, m2, phi, mH, mA, c_ba, mh=125.25, D=0.0):
    Rp = mass_basis(phi, c_ba); ms = np.array([mh, mH, mA, m1, m1, m2, m2])**2
    a = {k: real_rep(g) for k, g in zip(('1', '3', 'Q'), generators())}
    ap = {k: Rp.T @ M @ Rp for k, M in a.items()}                         # physical-physical block in the mass basis
    def Pi(X, Y, q2):
        bub = sum(ap[X][r, s] * ap[Y][r, s] * B22(q2, ms[r], ms[s], D) for r in range(7) for s in range(7))
        sea = sum(float(np.dot(a[X][:, :] @ Rp[:, r], a[Y][:, :] @ Rp[:, r])) * A0(ms[r], D) for r in range(7))     # sum_s a^X_sr a^Y_sr over all 10 gauge-basis s
        return (-2 * bub + sea) / (16 * np.pi**2)
    N = 1.0
    S = 16 * np.pi * (((Pi('3', '3', MZ**2) - Pi('3', 'Q', MZ**2)) - (Pi('3', '3', 0) - Pi('3', 'Q', 0))) / MZ**2)
    SU = 16 * np.pi * (((Pi('1', '1', MW**2) - Pi('3', 'Q', MW**2)) - (Pi('1', '1', 0) - Pi('3', 'Q', 0))) / MW**2)
    Tp = 4.0 / (AL * V**2) * (Pi('1', '1', 0) - Pi('3', '3', 0))
    return N * S, N * Tp, N * (SU - S), Pi('Q', 'Q', 0)
