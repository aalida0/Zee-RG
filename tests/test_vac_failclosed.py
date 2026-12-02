import json, numpy as np
from zee import vac, hgmodel as H

R = json.load(open('results/benchmarks.json'))


def setup(name='BM1'):
    r = R[name]; x = np.array(r['x']); eta = np.array(r['eta'])
    sc = H.scalar_sector(list(x))  # scalar-only fixture; no NuFIT or LFV input needed
    c = np.zeros(11); c[0], c[2], c[3], c[4], c[5] = sc['lam1'], sc['lam3'], sc['lam4'], sc['lam5'], sc['lam6']; c[1], c[6:] = eta[0], eta[1:]
    return c, sc


def test_gradient_matches_finite_difference():
    c, sc = setup(); V = 246.22
    args = (c, -c[0]/2, (sc['MHp']**2 - 0.5*V**2*c[2])/V**2, c[5]/2, (sc['M33']**2 - 0.5*V**2*c[7])/V**2, sc['mu']/V)
    p = np.random.default_rng(3).normal(size=10)
    v, g = vac.vgrad(p, *args)
    assert abs(v - float(vac.vfull(p, *args))) < 1e-12*max(1, abs(v))
    h = 1e-6; fd = np.array([(vac.vgrad(p + h*e, *args)[0] - vac.vgrad(p - h*e, *args)[0])/(2*h) for e in np.eye(10)])
    assert np.allclose(g, fd, rtol=1e-6, atol=1e-8)


def test_ew_vacuum_is_stationary():
    c, sc = setup()
    r = vac.global_search(c, sc, nstart=0)
    assert r['ew_grad'] < 1e-8


def test_all_failed_is_not_ok(monkeypatch):
    c, sc = setup()
    import scipy.optimize as so
    class Bad: fun = np.nan; x = np.full(10, np.nan); jac = np.full(10, np.nan)
    monkeypatch.setattr(vac, 'minimize', lambda *a, **k: Bad())
    r = vac.global_search(c, sc, nstart=5)
    assert r['status'] == 'unresolved' and not vac.global_ok(c, sc, nstart=5)[0]


def _syn(kind):
    c, sc = setup(); sc = dict(sc)
    if kind == 'singlet':      # negative singlet mass^2: charge-breaking minimum (eta+ vev) below the EW vacuum
        sc['M33'] = 20.0; c = c.copy(); c[7] = 3.0               # m_eta^2/v^2 = (M33^2 - lambda8 v^2/2)/v^2 < 0
    elif kind == 'h2':         # negative doublet mass^2: neutral minimum with <H2> != 0 below the EW vacuum
        sc['MHp'] = 20.0; c = c.copy(); c[2] = 8.0
    return c, sc


def test_synthetic_deeper_charge_breaking_minimum_is_found():
    c, sc = _syn('singlet')
    for ms in (True, False):
        r = vac.global_search(c, sc, nstart=10, mass_scaled=ms)
        assert r['status'] == 'deeper' and r['deepest'] < r['V_EW']
    assert not vac.global_ok(c, sc, nstart=10)[0]


def test_synthetic_deeper_neutral_minimum_is_found():
    c, sc = _syn('h2')
    assert vac.global_search(c, sc, nstart=10)['status'] == 'deeper'


def test_stationary_residuals_and_distinct_values_reported():
    c, sc = setup()
    r = vac.global_search(c, sc, nstart=40, rng=np.random.default_rng(0))
    assert r['status'] == 'ok' and r['res_max'] < 1e-5 and r['n_distinct'] >= 1 and r['ew_grad'] < 1e-8
    assert len(r['values']) == r['n_conv']


def test_mass_scaled_starts_extend_the_start_set():
    c, sc = setup(); rng = np.random.default_rng(0)
    a = vac._starts(rng, 5); b = vac._starts(np.random.default_rng(0), 5, (sc['MHp']/246.22, sc['M33']/246.22, abs(sc['mu'])/246.22))
    assert len(b) > len(a)
    big = vac._starts(np.random.default_rng(0), 0, (200.,))
    assert max(np.linalg.norm(p) for p in big) >= 199.999
