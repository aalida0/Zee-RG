"""P0.4 loop primitives: Ward identity, light-fermion asymptotics, degenerate-mass edge cases, box integrals."""
import numpy as np, pytest
from mpmath import mp, quad, mpf
from zee import lfv_loops as L


@pytest.mark.parametrize("m2,a", [(1.78**2, 500.**2), (100.**2, 300.**2), (163.**2, 400.**2), (2.0, 2.0), (1.0, 1.0)])
def test_ward_identity_three_routes(m2, a):
    f1, f2, f3 = L.F_zero_feynman(m2, a), L.F_zero_feynman_scalar(m2, a), float(L.F_zero(m2, a))
    assert f1 == pytest.approx(f3, abs=1e-12 * max(1, abs(f3)))
    assert f2 == pytest.approx(f3, abs=1e-12 * max(1, abs(f3)))


def test_equal_mass_edge_is_continuous():
    assert float(L.F_zero(1.0, 1.0 + 1e-7)) == pytest.approx(float(L.F_zero(1.0, 1.0)), abs=1e-7)


def test_sigma_a_light_fermion_limit_matches_cr_loop_check():
    # earlier verified monopole function: (4+3 ln r)/9 as r = m^2/M^2 -> 0
    r = 1e-8
    assert L.sigma_a(r, 1.0) == pytest.approx((4 + 3 * np.log(r)) / 9, abs=1e-6)


def test_sigma_b_light_fermion_limit():
    assert L.sigma_b(1e-8, 1.0) == pytest.approx(-1 / 18, abs=1e-7)


def test_box_integral_vs_quadrature():
    mp.dps = 30
    m2, a, b = 3.0, 5.0, 11.0
    ref = quad(lambda t: t * t / ((t + m2) ** 2 * (t + a) * (t + b)), [0, 1, 10, mp.inf])
    assert float(L.I_v(m2, a, b)) == pytest.approx(float(ref), rel=1e-10)


def test_box_integral_massless_branch():
    a, b = 5.0, 11.0
    assert float(L.I_v(0.0, a, b)) == pytest.approx(np.log(a / b) / (a - b), rel=1e-12)


def test_I4_closed_form_matches_quadrature_including_degenerate_poles():
    import numpy as np
    from zee import lfv_loops as L
    rng = np.random.default_rng(7)
    for _ in range(15):
        m1 = 10**rng.uniform(-6, 0)*3.2; a, b = 10**rng.uniform(4.5, 6.5, 2)
        for c in [(m1, m1, a, b), (m1, m1, a, a), (m1, 2.3*m1, a, b), (0.0, 0.0, a, b), (0.0, 0.0, a, a), (m1, m1, a, a*(1 + 1e-9))]:
            for p in (2, 1):
                if p == 1 and (c[0] == 0 or c[1] == 0): continue
                v, r = L.I4(p, *c), L.I4_quad(p, *c)
                assert np.isfinite(v) and abs(v - r) <= 1e-10*abs(r), (p, c, v, r)
