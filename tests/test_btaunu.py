"""V5 P0.2: B -> tau nu with the doublet and the doublet-singlet-mixed (lepton-number-violating) exchange, and the frozen acceptance rule."""
import numpy as np
import pytest
from zee import hgmodel as H
from zee import btaunu_rule as R

SC = dict(tb=1.5, phi=0.4, m1=300., m2=800., sba=0.999, cba=-0.0447)
MB = H.MB_MESON


def Dd_diag(tb):
    return np.diag(-np.sqrt(2)*tb*H.M_LEP/H.V).astype(complex)


def test_type1_one_state_limit():
    sc = dict(SC, phi=0.0, m1=400.)
    assert H.btaunu_ratio(Dd_diag(sc['tb']), sc, np.zeros((3, 3))) == pytest.approx((1 - MB**2*sc['tb']**2/400.**2)**2, rel=1e-12)


def test_singlet_term_vanishes_without_mixing_or_without_f_or_degenerate():
    D = Dd_diag(SC['tb']); f = np.zeros((3, 3)); f[0, 2] = 1e-2; f[1, 2] = 2e-2; f -= f.T
    r0 = H.btaunu_ratio(D, SC)
    assert H.btaunu_ratio(D, SC, np.zeros((3, 3))) == pytest.approx(r0, rel=1e-14)
    assert H.btaunu_ratio(D, dict(SC, phi=0.0), f) == pytest.approx(H.btaunu_ratio(D, dict(SC, phi=0.0)), rel=1e-14)
    assert H.btaunu_ratio(D, dict(SC, phi=np.pi/2), f) == pytest.approx(H.btaunu_ratio(D, dict(SC, phi=np.pi/2)), rel=1e-14)
    sd = dict(SC, m2=SC['m1'])
    assert H.btaunu_ratio(D, sd, f) == pytest.approx(H.btaunu_ratio(D, sd), rel=1e-14)


def test_singlet_term_is_incoherent_quadratic_and_phase_independent():
    D = Dd_diag(SC['tb']); f = np.zeros((3, 3), complex); f[0, 2] = 3e-2; f[1, 2] = 1e-2; f -= f.T
    r0 = H.btaunu_ratio(D, SC); d1 = H.btaunu_ratio(D, SC, f) - r0
    assert d1 > 0                                                      # adds, never interferes
    assert H.btaunu_ratio(D, SC, 2*f) - r0 == pytest.approx(4*d1, rel=1e-10)
    assert H.btaunu_ratio(D, SC, f*np.exp(1j*1.3)) - r0 == pytest.approx(d1, rel=1e-12)
    assert H.btaunu_ratio(D, SC, -f) - r0 == pytest.approx(d1, rel=1e-12)


def test_normalisation_from_mass_eigenstate_sum():
    """explicit sum over h_k of (quark vertex) x (lepton vertex)/M_k^2 with the charged mixing matrix; doublet and singlet lepton vertices carry U_kD and U_kS"""
    c, s = np.cos(SC['phi']), np.sin(SC['phi'])
    U = np.array([[c, s], [-s, c]])          # rows h1, h2; columns (doublet, singlet)
    M = np.array([SC['m1'], SC['m2']])
    kD = MB**2*SC['tb']*np.sum(U[:, 0]*U[:, 0]/M**2); kS = MB**2*SC['tb']*np.sum(U[:, 0]*U[:, 1]/M**2)
    f = np.zeros((3, 3)); f[1, 2] = 0.03; f -= f.T; D = Dd_diag(SC['tb'])
    y = 2*f[:, 2]; col = D[:, 2]*H.V/(np.sqrt(2)*H.M_LEP[2])
    ref = np.sum(abs(kD*col + np.array([0, 0, 1.0]))**2) + np.sum(abs(kS*y*H.V/(np.sqrt(2)*H.M_LEP[2]))**2)
    assert H.btaunu_ratio(D, SC, f) == pytest.approx(ref, rel=1e-13)
    assert kS == pytest.approx(MB**2*SC['tb']*c*s*(1/SC['m1']**2 - 1/SC['m2']**2), rel=1e-13)


def test_label_interchange_and_doublet_only_equivalence():
    D = Dd_diag(SC['tb']); f = np.zeros((3, 3)); f[0, 2] = 5e-2; f -= f.T
    a = H.btaunu_ratio(D, SC, f)
    b = H.btaunu_ratio(D, dict(SC, phi=np.pi/2 - SC['phi'], m1=SC['m2'], m2=SC['m1']), f)
    assert a == pytest.approx(b, rel=1e-13)


def test_frozen_rule_numbers():
    assert R.br_sm(3.82e-3) == pytest.approx(9.30e-5, rel=2e-3)
    assert 0.55 < R.R_MIN < 0.60 and 2.0 < R.R_MAX < 2.25
    assert R.btaunu_ok(1.0) and R.btaunu_ok(0.8) and not R.btaunu_ok(0.3) and not R.btaunu_ok(2.6)
    # the rule is the envelope: the SM point at the central V_ub is inside, R = 1
    assert R.R_MIN < 1 < R.R_MAX
