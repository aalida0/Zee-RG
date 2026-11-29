"""Electron/muon EDM regression: d_l vanish for real couplings, are linear in Im Y2^{tautau} for small phases (flavour-diagonal Barr-Zee), and are even under complex conjugation of the couplings (|d_l|)."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H
D = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_polished.json')))['BM1']
IM = [4, 6, 8, 10]       # Im Y2^{tt}, Im Y2^{tm}, Im Y2^{te}, Im Y2^{mt}


def _d(x):
    o = H.evaluate(list(x), 'NO', eta=D['eta'])['obs']; return o['d_e'], o['d_mu']


def _real():
    x = np.array(D['x'], float); x[IM] = 0.0; return x


def test_real_couplings_have_no_edm():
    assert _d(_real()) == (0.0, 0.0)


def test_linear_in_im_ytautau():
    x = _real(); out = []
    for v in (1e-3, 2e-3, 4e-3): x[4] = v; out.append(_d(x))
    for k in (0, 1):
        assert out[0][k] > 0 and out[1][k] == pytest.approx(2 * out[0][k], rel=1e-3) and out[2][k] == pytest.approx(4 * out[0][k], rel=1e-3)


def test_conjugation_even():
    x = np.array(D['x'], float); y = x.copy(); y[IM] *= -1
    assert _d(y) == pytest.approx(_d(x), rel=1e-9) and _d(x)[0] > 0
