import numpy as np
from zee import inverse as I


def _target(seed=2, scale=3e-11):
    rng = np.random.default_rng(seed)
    Z = rng.normal(size=(3, 3)) + 1j*rng.normal(size=(3, 3)); Z = (Z + Z.T)/2
    return Z*scale/abs(Z).max()


def test_any_complex_symmetric_target_is_reproduced_up_to_rephasing():
    tb, m1, m2, mu = 0.43, 600., 850., 500.
    for seed in (2, 3, 4):
        Z = _target(seed)
        for root in (0, 1):
            x, ok, Mp = I.reconstruct(Z, tb, m1, m2, mu, root=root, y_et=1e-5)
            assert ok
            assert abs(I.forward(x, tb, m1, m2, mu) - Mp).max() < 1e-9*abs(Z).max()


def test_forward_inverse_roundtrip_recovers_small_f_branch():
    tb, m1, m2, mu = 0.43, 600., 850., 500.
    x = np.array([1e-4, -3e-4, 2e-5, 0.02, 0.01, 3e-3, -2e-3, 1e-3, 5e-4, 4e-3, -1e-3])
    M = I.forward(x, tb, m1, m2, mu)
    r_true = x[0]/x[1]
    assert min(abs(r - r_true) for r in I.roots(M)) < 1e-9*abs(r_true)
