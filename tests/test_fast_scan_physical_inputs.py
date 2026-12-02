import numpy as np
from gate2.fast_scan import physical_inputs as P


def test_round_trip_both_signs_and_limits():
    rng = np.random.default_rng(1); n = 0
    for _ in range(3000):
        m1 = np.exp(rng.uniform(np.log(100), np.log(2000))); m2 = m1 * np.exp(rng.uniform(0, np.log(3)))
        mH = np.exp(rng.uniform(np.log(150), np.log(2000))); dHA = rng.choice([-1, 1]) * 10 ** rng.uniform(-3, np.log10(2))
        tb = np.exp(rng.uniform(np.log(.3), np.log(1.5))); c = rng.uniform(-.1, .1); phi = rng.uniform(0.05, np.pi / 2 - 0.05); l3 = rng.uniform(-.5, 1.5)
        xs, why = P.to_canonical(m1, m2, mH, dHA, tb, c, phi, l3)
        if xs is None: assert why == "mA2<=0"; continue
        x = np.zeros(19); x[11:19] = xs; p, _ = P.from_canonical(x); n += 1
        assert abs(p["m1"] / m1 - 1) < 1e-10 and abs(p["m2"] / m2 - 1) < 1e-10 and abs(p["mH"] / mH - 1) < 1e-9
        assert abs(p["c"] - c) < 1e-9 and abs(p["phi"] - phi) < 1e-8 and abs(p["dHA"] / dHA - 1) < 1e-8
    assert n > 2000


def test_domain_violations_are_reported_not_clipped():
    assert P.to_canonical(500, 400, 600, .1, 1, 0, .3, 0)[1] == "mass_order"
    assert P.to_canonical(500, 600, 100, .1, 1, 0, .3, 0)[1] == "mH<=mh"
    assert P.to_canonical(500, 600, 300, 5.0, 1, 0, .3, 0)[1] == "mA2<=0"
