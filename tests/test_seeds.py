"""Linear-inversion seed generator: M_nu is affine in the Yukawa block; inversion of an in-image target reproduces it; PMNS/Takagi round trip."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H, seeds as S, neutrino as N
D = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_polished.json')))['BM1']


def _pt():
    x = np.array(D['x'], float); return x, H.scalar_sector(x), H.unpack(x)


def test_affine_in_y():
    x, sc, (f, Y) = _pt(); M0, Ms = S.design(f, sc); y = x[2:11]
    M = N.mnu_hg_leading(f, H.M_LEP, Y, sc['tb'], sc['m1'], sc['m2'], sc['mu'])
    assert np.abs(M - (M0 + sum(yk * Mk for yk, Mk in zip(y, Ms)))).max() < 1e-12 * np.abs(M).max()


def test_inversion_reproduces_in_image_target():
    x, sc, (f, Y) = _pt()
    M = N.mnu_hg_leading(f, H.M_LEP, Y, sc['tb'], sc['m1'], sc['m2'], sc['mu']); y, ok = S.invert(f, sc, M, ybox=1.0)
    M2 = N.mnu_hg_leading(f, H.M_LEP, S._y_to_Y(y), sc['tb'], sc['m1'], sc['m2'], sc['mu'])
    assert np.abs(M2 - M).max() < 1e-9 * np.abs(M).max()


def test_pmns_takagi_roundtrip():
    t = H.OSC['NO']; rng = np.random.default_rng(0)
    M = S.target(rng, 0.01, {k: (v[0], 0.0) for k, v in t.items()}); o = N.oscillation_observables(M, 'NO')
    assert o['s12sq'] == pytest.approx(t['s12'][0], rel=1e-6) and o['s13sq'] == pytest.approx(t['s13'][0], rel=1e-6) and o['dm21_eV2'] == pytest.approx(t['dm21'][0], rel=1e-6)
