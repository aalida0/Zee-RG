"""R_screen witness: the stored vector reproduces its chi2_acc and passes the full screen gate in a fresh process.
Collider/HiggsTools cuts are checked when HiggsTools is installed; the rest (hard limits, DY, bs gamma, vacuum, RG start) always."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
W = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json')))


def test_witness_reproduces_chi2_and_hard_cuts():
    from zee import hgmodel as H
    e = H.evaluate(list(W['x']), 'NO', eta=np.array(W['eta']))
    assert e['chi2_acc'] == pytest.approx(W['chi2'], rel=1e-6) and 5.0 < e['chi2_acc'] < 6.0
    assert all(e['obs'][k] <= l for k, l in H.hard_limits().items())


def test_witness_passes_full_screen_gate():
    import accept as A
    try: import hcoll; col = True
    except Exception: col = False
    q = A.accept(np.array(W['x']), np.array(W['eta']), cmin=W['chi2'], collider=col, n_vac=40)
    assert not q['failed_cuts'], q['failed_cuts']
    assert q['Lf'] > 11.0 and q['cuts']['vacuum'] and q['cuts']['rg_start']       # RG-valid to ~5e11 GeV (ended by unitarity)
    if col: assert q['status'] == 'PASS' and q['cuts']['HB'] and q['cuts']['HS'] and q['cuts']['h_tau_mu']
