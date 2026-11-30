"""V6 P0.1: the Delta m_Bs and B -> tau nu windows are requirements (hard cuts) in the validator, the cheap gate and the reference objective."""
import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
sys.path[:0] = [ROOT, ROOT + '/gate1', ROOT + '/gate2']
from zee import hgmodel as H, bmixing as BM, btaunu_rule as BR


def test_windows_match_frozen_rules():
    w = H.window_limits()
    assert w['dF2_ratio'] == (BM.R_MIN, BM.R_MAX) and w['Btaunu_ratio'] == (BR.R_MIN, BR.R_MAX)
    assert abs(BM.R_MIN - 0.897) < 1e-3 and abs(BM.R_MAX - 1.110) < 1e-3 and abs(BR.R_MIN - 0.573) < 1e-3 and abs(BR.R_MAX - 2.135) < 1e-3


def test_window_ok_edges_and_nan():
    lo, hi = BM.R_MIN, BM.R_MAX
    assert H.window_ok({'dF2_ratio': 1.0, 'Btaunu_ratio': 1.0}) == {'dF2_ratio': True, 'Btaunu_ratio': True}
    assert not H.window_ok({'dF2_ratio': lo * 0.999, 'Btaunu_ratio': 1.0})['dF2_ratio']
    assert not H.window_ok({'dF2_ratio': hi * 1.001, 'Btaunu_ratio': 1.0})['dF2_ratio']
    assert not H.window_ok({'dF2_ratio': 1.0, 'Btaunu_ratio': BR.R_MAX * 1.001})['Btaunu_ratio']
    assert not H.window_ok({'dF2_ratio': float('nan'), 'Btaunu_ratio': 1.0})['dF2_ratio']          # NaN fails closed


def test_accept_and_gate_reject_outside_window():
    import accept as AC, campaign as C
    d = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json'))); x, eta = np.array(d['x'], float), np.array(d['eta'], float)
    e = H.evaluate(list(x), 'NO', eta=eta); o = dict(e['obs'])
    assert all(H.window_ok(o).values())
    o['dF2_ratio'] = 1.5; assert not all(H.window_ok(o).values())
    r = AC.accept(x, eta, 5.62, collider=False, n_vac=5)                                            # accept records the window cuts and passes them for the witness
    assert r['cuts'].get('win_dF2_ratio') is True and r['cuts'].get('win_Btaunu_ratio') is True
    ok, info, why = C.stage_gate(x, eta, 6.0); assert ok                                            # witness passes both windows


def test_nested_chi2_classes_and_generation_window():
    import accept as AC
    assert AC.DCHI2_GEN == 10.0 and AC.DCHI2_NESTED == (3.84, 6.0, 10.0)
    c0 = 5.6
    assert AC.chi2_class(c0 + 3.0, c0) == 'D3.84' and AC.chi2_class(c0 + 5.0, c0) == 'D6' and AC.chi2_class(c0 + 9.99, c0) == 'D10' and AC.chi2_class(c0 + 10.5, c0) is None
    d = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json'))); x, eta = np.array(d['x'], float), np.array(d['eta'], float)
    r = AC.accept(x, eta, 5.62, collider=False, n_vac=5)
    assert r['chi2_class'] == 'D3.84' and r['lfv']['overall'] == 'UNRESOLVED'
