"""HFLAV-Tau 2023 universality likelihood (pure leptonic ratios with correlations)."""
import numpy as np
import pytest
from zee import hgmodel as H


def test_sm_point_chi2():
    v = np.array([1.0016, 1.0018]); s = np.array([.0014, .0014]); R = H.UNIV_CORR   # two independent ratios (V2); g_mu/g_e is redundant
    C = R*np.outer(s, s); r = 1 - v
    chi = float(r @ np.linalg.solve(C, r))
    got = float(np.sum(H.univ_resid(dict(tm=1.0, te=1.0, me=1.0))**2))
    assert abs(chi - got) < 1e-6 and abs(got - chi) < 1e-9 and 1.5 < got < 2.0


def test_central_values_and_consistency():
    assert H.UNIV["tm"][0] == 1.0016 and H.UNIV["te"][0] == 1.0018 and H.UNIV["me"][0] == 1.0002
    assert abs(1.0018/1.0016 - 1.0002) < 3e-5                      # g_mu/g_e = (g_tau/g_e)/(g_tau/g_mu)
    assert np.all(np.linalg.eigvalsh(H.UNIV_CORR) > 0)


def test_minimum_at_central_values():
    d = dict(tm=1.0016, te=1.0018, me=1.0002)
    assert np.sum(H.univ_resid(d)**2) < 1e-9


def test_doublet_scalar_correction_is_quadratic_and_bounded():
    """D-induced charged-scalar exchange: rate factor 1 + n_j n_i S_D^2/(32 G_F^2), no interference with V-A; magnitude at the box edge (|D| = 0.37, M = 100 GeV)"""
    sc = dict(phi=0.0, m1=100., m2=1e4); f = np.zeros((3, 3)); Dd = np.zeros((3, 3), complex); Dd[2, 2] = Dd[1, 1] = 0.37
    u, d = H.universality(f, sc, Dd)
    rate_te = (u['te'] * 1.0)**2   # g_tau/g_e = sqrt(1 + delta_te)/1 (e,mu decay unaffected), only tau->mu is shifted: g_tm/g_me ... compare against the formula
    dtm = 0.37**2 * 0.37**2 / (1e4)**2 * (1 / (32 * H.GF**2))
    assert u['te'] == pytest.approx(np.sqrt(1 + dtm), rel=1e-12) and 0.01 < dtm < 0.1       # a few percent at the lowest mass: not negligible there
    sc5 = dict(sc, m1=500.); u5, _ = H.universality(f, sc5, Dd); assert abs(u5['te'] - 1) < 1e-4    # negligible from 500 GeV
    Dd2 = Dd.copy(); Dd2 *= 0; assert H.universality(f, sc, Dd2)[0]['te'] == 1.0
