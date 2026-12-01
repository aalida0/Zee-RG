"""V5 P0.2: Delta m_Bs with two charged scalars (zee/bmixing.py)."""
import numpy as np
import mpmath as mp
import pytest
from zee import bmixing as B

MT, MW = B.MT, B.MW


def test_sww_is_inami_lim():
    for x in (0.3, 2.0, 4.1, 9.0):
        s0 = (4*x - 11*x*x + x**3)/(4*(1-x)**2) - 3*x**3*np.log(x)/(2*(1-x)**3)
        assert B.S_WW(x) == pytest.approx(4*s0/x, rel=1e-12)


def test_decoupling_to_sm():
    for phi in (0.0, 0.7, 1.2):
        assert abs(B.dmBs_ratio(3.0, phi, 5e5, 8e5) - 1) < 1e-4
    r = [B.dmBs_ratio(1.5, 0.4, M, 1.6*M) - 1 for M in (500., 1000., 2000.)]
    assert r[0] > r[1] > r[2] > 0 and r[0]/r[2] > 8      # NP shift falls at least like a power of M


def test_single_state_matches_published_formula_and_proxy():
    for M in (100., 300., 1000.):
        y = MT**2/M**2
        f = y*((1 + y)/(1 - y)**2 + 2*y*np.log(y)/(1 - y)**3)
        assert B.S_HH_pair(MT, M, M) == pytest.approx(f, rel=1e-10)
    # Cheng-Yang-Yuan (arXiv:1401.6657) fit at 500 GeV: 1 + 0.035 X^4 + 0.2 X^2
    for X in (0.5, 1.0, 2.0):
        r = B.dmBs_ratio(X, 0.0, 500., 900.)
        assert r == pytest.approx(1 + 0.035*X**4 + 0.2*X**2, rel=0.02)


def test_pure_doublet_ignores_the_singlet_state():
    r1 = B.dmBs_ratio(1.7, 0.0, 400., 250.); r2 = B.dmBs_ratio(1.7, 0.0, 400., 5000.)
    assert r1 == pytest.approx(r2, rel=1e-12)
    r3 = B.dmBs_ratio(1.7, np.pi/2, 250., 400.)         # doublet is the second state
    assert r3 == pytest.approx(r1, rel=1e-12)


def test_degenerate_masses_independent_of_mixing():
    vals = [B.dmBs_ratio(2.0, p, 350., 350.) for p in np.linspace(0, np.pi/2, 7)]
    assert max(vals) - min(vals) < 1e-12*abs(vals[0])
    single = B.dmBs_ratio(2.0, 0.0, 350., 1e5)
    assert vals[0] == pytest.approx(single, rel=1e-12)


def test_label_interchange():
    a = B.dmBs_ratio(1.3, 0.35, 300., 700.)
    b = B.dmBs_ratio(1.3, np.pi/2 - 0.35, 700., 300.)
    assert a == pytest.approx(b, rel=1e-13)
    assert B.dmBs_ratio(1.3, 0.35 + np.pi, 300., 700.) == pytest.approx(a, rel=1e-13)   # sign of the mixing is irrelevant (only w_i enters)


def test_mixed_box_symmetry_and_independent_integral():
    mp.mp.dps = 30
    m2 = MT**2
    for a1, a2 in ((300.**2, 800.**2), (120.**2, 170.**2), (50.**2, 4000.**2)):
        ref = mp.quad(lambda t: t*t/((t + m2)**2*(t + a1)*(t + a2)), [0, m2, a1, a2, 10*max(a1, a2), mp.inf])
        assert B.I_box(m2, a1, a2) == pytest.approx(float(ref), rel=1e-9)
        assert B.I_box(m2, a1, a2) == B.I_box(m2, a2, a1)


def test_continuity_near_degeneracy_and_near_top_mass():
    m2 = MT**2
    for M in (60., MT, 400.):
        a = M*M
        base = B.I_box(m2, a, a)
        for eps in (1e-9, 1e-6, 1e-4, 1e-2):
            assert B.I_box(m2, a, a*(1 + eps)) == pytest.approx(base, rel=3*eps + 1e-9)
    # no spikes through M = m_t or M = M_W (removable 0/0 points): the second difference of a smooth function is tiny
    for grid, f in ((np.linspace(0.9*MT, 1.1*MT, 41), lambda M: B.dmBs_ratio(1.0, 0.3, M, 900.)),
                    (np.linspace(0.97*MT, 1.03*MT, 61), lambda M: B.S_WH_single(MT, M)),
                    (np.linspace(0.97*MW, 1.03*MW, 61), lambda M: B.S_WH_single(MT, M)),
                    (np.linspace(0.97*MT, 1.03*MT, 61), lambda M: B.S_HH_pair(MT, M, 900.))):
        v = np.array([f(M) for M in grid])
        assert np.all(np.isfinite(v)) and np.max(np.abs(np.diff(v, 2))) < 1e-3*np.max(np.abs(v))
    assert B.S_WH_single(MT, MT) == pytest.approx(0.5*(B.S_WH_single(MT, MT*(1 - 1e-4)) + B.S_WH_single(MT, MT*(1 + 1e-4))), rel=1e-6)
    assert B.S_WH_single(MT, MW) == pytest.approx(0.5*(B.S_WH_single(MT, MW*(1 - 1e-4)) + B.S_WH_single(MT, MW*(1 + 1e-4))), rel=1e-6)


def test_mixed_term_is_present():
    """with unequal masses and strong mixing the H1H2 box differs from the w-weighted sum of single-state boxes"""
    phi = np.pi/4; m1, m2 = 150., 400.
    full = B.dmBs_ratio(2.0, phi, m1, m2, parts=True)[2]
    diag = 0.5**2*(B.S_HH_pair(MT, m1, m1) + B.S_HH_pair(MT, m2, m2))*16/B.S_WW(MT**2/MW**2)
    assert full > diag*1.0 and abs(full - diag) > 1e-3
    assert B.S_HH_pair(MT, m1, m2) == pytest.approx(B.S_HH_pair(MT, m2, m1), rel=1e-13)
    # S_12 lies between S_11 and S_22
    lo, hi = sorted([B.S_HH_pair(MT, m1, m1), B.S_HH_pair(MT, m2, m2)])
    assert lo < B.S_HH_pair(MT, m1, m2) < hi


def test_window_and_eligibility_rule():
    assert B.R_MIN == pytest.approx(17.765/19.8) and B.R_MAX == pytest.approx(17.765/16.0)
    assert B.dF2_ok(1.0) and not B.dF2_ok(1.2) and not B.dF2_ok(0.85)
