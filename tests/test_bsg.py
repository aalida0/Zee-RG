"""B -> X_s gamma charged-scalar weights and loop functions (V5 P0.1).  Weights: the charged state h_i^+ has doublet component U_{iD} = (cos phi, -sin phi); the vertex carries U_{iD}
and the contribution its square w_i = U_{iD}^2, with sum_i w_i = 1."""
import numpy as np
import pytest
from zee import flavour as FL


def test_loop_functions_continuous_through_y_equal_1():
    lim = dict(F7_1=-5 / 48, F7_2=-7 / 36, F8_1=-1 / 16, F8_2=-1 / 6)
    for nm, v in lim.items():
        f = getattr(FL, nm)
        assert f(1.0) == pytest.approx(v, rel=1e-9)
        for d in (1e-1, 3e-2, 1.9e-2, 2.1e-2, 1e-3, 1e-6, -1e-6, -1e-3, -2e-2):
            assert f(1 + d) == pytest.approx(v, rel=0.2)          # smooth; neighbours within 20%
        ys = np.linspace(0.97, 1.03, 61); vals = np.array([f(y) for y in ys]); assert np.max(abs(np.diff(vals))) < 5e-3     # no jump across the switch at |y-1| = 0.02


def test_closed_form_unchanged_away_from_one():
    for y in (0.2, 0.5, 2.0, 5.0):
        assert FL.F7_1(y) == FL._F7_1(y) and FL.F8_2(y) == FL._F8_2(y)


def test_degenerate_masses_independent_of_mixing():
    ref = FL.bsg_e4(dict(tb=2.0, phi=0.0, m1=400., m2=400.))
    for deg in (0, 30, 45, 60, 90): assert FL.bsg_e4(dict(tb=2.0, phi=np.radians(deg), m1=400., m2=400.)) == pytest.approx(ref, rel=1e-12)


def test_pure_doublet_limits_and_label_exchange():
    one = lambda m, tb: FL.bsg_e4(dict(tb=tb, phi=0.0, m1=m, m2=3000.))                      # h1 pure doublet; h2 pure singlet has no quark coupling
    y = FL.MT160**2 / 500.**2; C7 = 4.0 * (FL._F7_1(y) / 3 - FL._F7_2(y)); C8 = 4.0 * (FL._F8_1(y) / 3 - FL._F8_2(y))
    assert one(500., 2.0) == pytest.approx(3.36 - 8.22 * C7 - 1.99 * C8, rel=1e-12)
    a = FL.bsg_e4(dict(tb=1.5, phi=0.4, m1=300., m2=700.)); b = FL.bsg_e4(dict(tb=1.5, phi=np.pi / 2 - 0.4, m1=700., m2=300.))
    assert a == pytest.approx(b, rel=1e-12)                                                    # exchanging the labels and the weights
    assert FL.bsg_e4(dict(tb=1.5, phi=np.pi / 2, m1=300., m2=700.)) == pytest.approx(one(700., 1.5), rel=1e-12)


def test_weights_sum_to_one_not_fourth_power():
    for deg in (30, 45, 60):
        c2, s2 = np.cos(np.radians(deg))**2, np.sin(np.radians(deg))**2; assert c2 + s2 == pytest.approx(1.0); assert c2**2 + s2**2 < 1.0 - 1e-3
