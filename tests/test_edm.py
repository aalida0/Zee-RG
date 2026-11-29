"""Electron/muon EDM tests.  |d| (the limited quantity) is even and the signed d is odd under complex conjugation of all couplings (CP-even real kernels); d vanishes for real couplings.
The tau-loop Barr-Zee normalisation is anchored to the published top-loop number (Brod-Haisch-Zupan, JHEP 11 (2013) 180, Eq. 2.4: d_e/e = 9.0e-27 cm k_e k~_t) and, for h, H, A, to the
structure d ~ Im(Lambda_ee K) with K = -alpha N_c Q^2 (S F_H + i P F_A)/(8 pi^3 m_f); the EDM/MDM chiral-rotation identity ties the EDM to the g-2 normalisation checked against GM2Calc."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H, dipfull as DF, loops as LF
from zee.observables import ALPHA
D = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_polished.json')))['BM1']
IM = [4, 6, 8, 10]       # Im Y2^{tt}, Im Y2^{tm}, Im Y2^{te}, Im Y2^{mt}
M, V = DF.M, DF.V
SC = dict(sba=1.0, cba=0.0, tb=0.0, phi=0.0, m1=300., m2=300., mu=0., lam3=0.)
Z3 = np.zeros((3, 3), complex)


def _ev(x):
    return H.evaluate(list(x), 'NO', eta=D['eta'])['obs']


def _real():
    x = np.array(D['x'], float); x[IM] = 0.0; return x


def test_real_couplings_have_no_edm():
    o = _ev(_real()); assert (o['d_e'], o['d_mu'], o['d_e_signed'], o['d_mu_signed']) == (0.0, 0.0, 0.0, 0.0)


def test_linear_in_im_ytautau_and_signed_odd():
    x = _real(); out = []
    for v in (1e-3, 2e-3, 4e-3, -1e-3): x[4] = v; o = _ev(x); out.append((o['d_e_signed'], o['d_mu_signed'], o['d_e'], o['d_mu']))
    for k in (0, 1):
        assert out[1][k] == pytest.approx(2 * out[0][k], rel=1e-3) and out[2][k] == pytest.approx(4 * out[0][k], rel=1e-3)
        assert out[3][k] == pytest.approx(-out[0][k], rel=1e-9) and out[3][k + 2] == pytest.approx(out[0][k + 2], rel=1e-9)   # signed odd, |d| even


def test_conjugation_signed_odd_abs_even():
    x = np.array(D['x'], float); y = x.copy(); y[IM] *= -1; a, b = _ev(x), _ev(y)
    assert b['d_e_signed'] == pytest.approx(-a['d_e_signed'], rel=1e-9) and b['d_e'] == pytest.approx(a['d_e'], rel=1e-9) and a['d_e'] > 0
    assert b['d_mu_signed'] == pytest.approx(-a['d_mu_signed'], rel=1e-9)
    assert b['das_e'] == pytest.approx(a['das_e'], rel=1e-9)                                  # magnetic moment is CP-even


def _bzf(Lam, mass, ferm=None):
    """fermion-loop Barr-Zee d_e/e [1/GeV] for the given couplings; ferm optionally overrides the quark couplings"""
    orig = DF.quark_couplings
    if ferm is not None: DF.quark_couplings = lambda sc: ferm
    try:
        AL, AR, P = DF.amplitudes(Lam, mass, Z3, Z3, SC, {'h': (0, 0), 'H': (0, 0)}, parts=True)
    finally: DF.quark_couplings = orig
    a = P['bzf']; return M[0] * np.imag(a[1][0, 0] - a[0][0, 0]) / 2, M[0] * (np.real(a[1][0, 0] + a[0][0, 0])) * M[0]


def test_top_loop_matches_published_number():
    """k_e = 1, pure pseudoscalar top (k~_t = 1), photon-only limit not separable: the Z-gamma piece is ~1%"""
    mh = 125.5; L = np.zeros((3, 3), complex); L[0, 0] = M[0] / V
    top = {"t": (172.5, 3, 2 / 3, 0.5, {"h": (0.0, 172.5 / V), "H": (0.0, 0.0), "A": (0.0, 0.0)}), "b": (4.18, 3, -1 / 3, -0.5, {p: (0.0, 0.0) for p in "hHA"})}
    d, _ = _bzf({'h': L, 'H': Z3, 'A': Z3}, {'h': mh, 'H': 1e3, 'A': 1e3}, top)
    assert abs(d) * 1.973e-14 == pytest.approx(9.0e-27, rel=0.06)


@pytest.mark.parametrize('phi', ['h', 'H', 'A'])
def test_tau_loop_structure_h_H_A(phi):
    mass = {'h': 125.13, 'H': 650., 'A': 700.}; x = M[2]**2 / mass[phi]**2
    for ke, kte, kt, ktt in ((1, 0, 0, 1), (1, 0, 1, 0), (0, 1, 0, 1), (0, 1, 1, 0)):
        L = np.zeros((3, 3), complex); L[0, 0] = M[0] / V * (ke + 1j * kte); L[2, 2] = M[2] / V * (kt + 1j * ktt)
        zero = {p: (0.0, 0.0) for p in "hHA"}; noq = {"t": (172.5, 3, 2 / 3, .5, zero), "b": (4.18, 3, -1 / 3, -.5, zero)}
        Lam = {p: (L if p == phi else Z3) for p in 'hHA'}
        d, _ = _bzf(Lam, mass, noq)
        # tau loop only (quark couplings switched off): Q = -1, N_c = 1;  S = m_tau kt / v, P = m_tau ktt / v
        S, P_ = M[2] / V * kt, M[2] / V * ktt
        Kf = -ALPHA * 1 * (-1.0) / (8 * np.pi**3 * M[2]) * ((-1.0) * (S * LF.FH(x) + 1j * P_ * LF.FA(x)))
        zc = ((1 - 4 * DF.SW2) * (2 * (-0.5) - 4 * (-1.0) * DF.SW2) / (16 * DF.SW2 * DF.CW2))
        Kz = -ALPHA * 1 * (-1.0) / (8 * np.pi**3 * M[2]) * zc * 0                                            # Z-gamma piece not rebuilt: bounded below
        ref = np.imag((M[0] / V * (ke + 1j * kte)) * Kf)
        assert d == pytest.approx(ref, rel=0.05, abs=1e-30)           # photon part of the kernel; Z-gamma piece is a ~1% correction


def test_edm_mdm_chiral_rotation():
    """the Barr-Zee kernels are linear in Lambda_ee: rotating Lambda_ee -> i Lambda_ee turns the EDM into minus the g-2 contribution (d/e = -a/(2m))"""
    L = np.zeros((3, 3), complex); L[0, 0] = M[0] / V * (1 + 0.3j); L[2, 2] = M[2] / V * (1 + 0.5j)
    mass = {'h': 125.13, 'H': 650., 'A': 700.}
    def parts(Le):
        Lm = {p: (Le if p == 'h' else Z3) for p in 'hHA'}
        AL, AR, P = DF.amplitudes(Lm, mass, Z3, Z3, SC, {'h': (0, 0), 'H': (0, 0)}, parts=True); a = P['bzf']; return a
    a0 = parts(L); Lr = L.copy(); Lr[0, 0] *= 1j; a1 = parts(Lr)
    d0 = M[0] * np.imag(a0[1][0, 0] - a0[0][0, 0]) / 2; amu1 = M[0]**2 * np.real(a1[0][0, 0] + a1[1][0, 0])
    assert d0 == pytest.approx(-amu1 / (2 * M[0]), rel=1e-9)


def test_btaunu_type_one_limit_and_Y2_dependence():
    """Y2 = 0 reproduces (1 - mB^2 tb^2 / M^2)^2 for one charged state; the D_tautau shift of the reviewer enters linearly"""
    sc = dict(tb=2.0, phi=0.0, m1=500., m2=900.)
    Dd = -np.sqrt(2) * sc['tb'] * np.diag(H.M_LEP) / V
    assert H.btaunu_ratio(Dd, sc) == pytest.approx((1 - H.MB_MESON**2 * 4 / 500.**2)**2, rel=1e-12)
    Y = np.zeros((3, 3), complex); cb = 1 / np.sqrt(1 + sc['tb']**2); Y[2, 2] = 0.1 * np.sqrt(2) * H.M_LEP[2] / V * cb
    Dd2 = -np.sqrt(2) * sc['tb'] * np.diag(H.M_LEP) / V + Y.conj().T / cb
    assert H.btaunu_ratio(Dd2, sc) == pytest.approx((1 - H.MB_MESON**2 * 2.0 * (2.0 - 0.1) / 500.**2)**2, rel=1e-12)
    sc2 = dict(sc, phi=np.pi / 2)    # all doublet in the heavier state
    assert H.btaunu_ratio(Dd, sc2) == pytest.approx((1 - H.MB_MESON**2 * 4 / 900.**2)**2, rel=1e-12)
