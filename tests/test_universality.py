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


# ---------- V5 P0.3: complete finite-mass rates ----------
from zee import univ_full as UF, univ_trace as UT


@pytest.mark.parametrize('x', [0.0035, 0.1, 0.3])
def test_michel_forms_against_independent_spinor_trace(x):
    r0 = UT.rate(1e-8, 1, 0); f, g = UF.f_ph(x), UF.g_ph(x)
    for v, s in ((1.0, 0.0), (0.0, 1.0), (0.7 + 0.2j, -0.3 + 0.5j)):
        num = UT.rate(x, v, s) / r0; ana = abs(v)**2 * f + abs(s)**2 * f / 4 + 2 * np.sqrt(x) * g * np.real(v * np.conj(s))
        assert num == pytest.approx(ana, rel=2e-4)


def test_aligned_2hdm_anchor_krawczyk_temes():
    tb, M = 3.0, 300.; sc = dict(phi=0.0, m1=M, m2=1e5, tb=tb); Dd = np.diag(-np.sqrt(2) * tb * UF.M_LEP / 246.21965).astype(complex)
    for j, i in ((2, 1), (1, 0), (2, 0)):
        x = (UF.M_LEP[i] / UF.M_LEP[j])**2
        lit = 1 - 2 * tb**2 * UF.M_LEP[i]**2 / M**2 * UF.g_ph(x) / UF.f_ph(x) + tb**4 * UF.M_LEP[i]**2 * UF.M_LEP[j]**2 / (4 * M**4)
        assert UF.rate_ratio(j, i, np.zeros((3, 3)), Dd, sc) == pytest.approx(lit, rel=1e-9)


def test_singlet_limit_reproduces_HG():
    f = np.zeros((3, 3), complex); f[1, 2] = 0.05; f[2, 1] = -0.05; sc = dict(phi=0.0, m1=400., m2=500., tb=1.0)
    eps = np.sqrt(2) / UF.GF * (np.sin(0.0)**2 / 400.**2 + np.cos(0.0)**2 / 500.**2)
    R = UF.rate_ratio(2, 1, f, np.zeros((3, 3), complex), sc)
    assert R == pytest.approx((1 + eps * abs(f[1, 2])**2 / 2)**2, rel=1e-12)     # amplitude 1 + eps |f|^2/2: HG g_ab = sqrt(1 + eps |f|^2) to first order
    assert R > 1


def test_sm_limit_symmetries_and_mixed_term():
    z = np.zeros((3, 3), complex)
    for sc in (dict(phi=0.3, m1=300., m2=800., tb=1.0),):
        assert UF.universality_full(z, z, sc) == {k: pytest.approx(1.0, abs=1e-15) for k in ('te', 'tm', 'me')}
    rng = np.random.default_rng(3); f = rng.normal(size=(3, 3)) * .05; f = f - f.T; D = (rng.normal(size=(3, 3)) + 1j * rng.normal(size=(3, 3))) * .2
    a = dict(phi=0.4, m1=250., m2=700., tb=2.0)
    R = UF.universality_full(f, D, a); Rc = UF.universality_full(f.conj(), D.conj(), a)
    for k in R: assert R[k] == pytest.approx(Rc[k], rel=1e-12)                                   # complex conjugation of all couplings
    # degenerate charged masses or zero mixing: no mixed (LNV) exchange; the result then does not depend on phi
    b1 = dict(a, m1=400., m2=400., phi=0.2); b2 = dict(b1, phi=1.0)
    for k in R: assert UF.universality_full(f, D, b1)[k] == pytest.approx(UF.universality_full(f, D, b2)[k], rel=1e-12)
    assert UF.rate_ratio(2, 1, f, D, dict(a, phi=0.0), parts=True)[1]['lnv'] == 0.0


def test_offdiagonal_D_reaches_0p526_and_correction_size():
    assert 0.1 * np.sqrt(2) * np.sqrt(1 + 3.58**2) == pytest.approx(0.5257, abs=1e-3)
    z = np.zeros((3, 3), complex); D = z.copy(); D[1, 2] = D[2, 1] = 0.526                         # largest off-diagonal entries of the box
    R = UF.rate_ratio(2, 1, z, D, dict(phi=0.0, m1=100., m2=1e5, tb=1.0)); assert R > 1.0
    for M, lim in ((100., 0.2), (300., 5e-3), (500., 1e-3)): assert UF.rate_ratio(2, 1, z, D, dict(phi=0.0, m1=M, m2=1e5, tb=1.0)) - 1 < lim


# ---------- V6 P0.3 ----------
def test_sm_limit_all_ratios_and_gF_shift_cancels():
    z = np.zeros((3, 3), complex); sc = dict(phi=0.3, m1=200., m2=900., tb=2.0)
    R = UF.universality_full(z, z, sc); assert all(abs(v - 1.0) < 1e-14 for v in R.values())      # SM limit: every rate ratio is one
    uni, dme = H.universality(z, sc, None); assert all(abs(v - 1.0) < 1e-14 for v in uni.values()) and abs(dme) < 1e-14
    f = np.zeros((3, 3), complex); f[0, 2], f[2, 0] = 1e-3, -1e-3; D = np.zeros((3, 3), complex); D[1, 2] = D[2, 1] = 0.3
    base, _ = H.universality(f, sc, D)
    R = UF.universality_full(f, D, sc); lam = 1.0 + 3e-3                                           # a common shift of G_F (all three rates scale alike)
    g = {k: np.sqrt(lam * v) for k, v in R.items()}
    shifted = {"tm": g["te"] / g["me"], "te": g["tm"] / g["me"], "me": g["tm"] / g["te"]}
    for k in ("tm", "te"): assert shifted[k] == pytest.approx(base[k], rel=1e-12)                  # the two independent ratios do not depend on the G_F extracted from mu decay


def test_coherent_same_flavour_singlet_interference():
    # singlet only, tau -> mu: the channel nu_tau nubar_mu is coherent with V-A, v = 1 - kappa y_ij y*_ji = 1 + kappa |y|^2 because y_ji = -y_ij (constructive, HG eqs. 3.28-3.33)
    sc = dict(phi=0.0, m1=1e5, m2=150., tb=1.0); f = np.zeros((3, 3), complex); f[1, 2] = 0.05; f[2, 1] = -0.05; y = 2 * f
    kap = (1 / sc['m2']**2) * np.sqrt(2) / (8 * UF.GF)                                                   # S_f at phi = 0
    R = UF.rate_ratio(2, 1, f, np.zeros((3, 3), complex), sc)
    coh = (1 + kap * abs(y[1, 2])**2)**2                                                          # the (a,b) = (j,i) channel
    assert R == pytest.approx(coh, rel=1e-12) and R > 1.0


def test_D_bound_complex_entries_real_and_imaginary_parts():
    # |D_ij| <= 0.526 bounds the complex entry; the real and imaginary parts are each bounded by it, and the rate depends on |D|^2 only (for a single entry), so a phase does not change it
    z = np.zeros((3, 3), complex); sc = dict(phi=0.0, m1=150., m2=1e5, tb=1.0)
    r = []
    for ph in (0.0, 0.7, np.pi / 2):
        D = z.copy(); D[1, 2] = D[2, 1] = 0.526 * np.exp(1j * ph); r.append(UF.rate_ratio(2, 1, z, D, sc))
    assert max(r) - min(r) < 1e-12 * max(r)
