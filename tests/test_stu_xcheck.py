"""Independent real-field cross-check of the physical-scalar part of S, T, U (gate2/stu_xcheck.py) against zee.stu.stu(..., vvphi=False), at nonzero charged mixing, mass splittings and c_{b-a}."""
import os, sys, numpy as np, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate2')]
import stu_xcheck as XC
from zee import stu as X
PTS = [(300., 800., 0.7, 350., 420., 0.0), (300., 800., 0.7, 350., 420., 0.3), (500., 640., 0.4, 560., 540., 0.1), (200., 900., 1.1, 300., 700., 0.2), (612., 869., 0.35, 652., 629., 0.0009)]


@pytest.mark.parametrize('pt', PTS)
def test_S_T_SU_agree_with_independent_calculation(pt):
    S, T, U, qq = XC.stu_indep(*pt); s, t, u = X.stu(*pt, vvphi=False)
    assert abs(qq) < 1e-9                                                # Ward identity Pi_QQ(0) = 0 of the summed loops
    # overall sign of the loop normalisation is a convention of the independent routine (fixed by the inert-doublet T): all three flip together
    assert np.isclose(-T, t, rtol=1e-8, atol=1e-12) and np.isclose(-S, s, rtol=1e-8, atol=1e-12) and np.isclose(-(S + U), s + u, rtol=1e-8, atol=1e-12)


def test_independent_calculation_is_UV_finite():
    a = XC.stu_indep(*PTS[1], D=0.0)[:3]; b = XC.stu_indep(*PTS[1], D=3.0)[:3]
    assert np.allclose(a, b, rtol=1e-9, atol=1e-12)
