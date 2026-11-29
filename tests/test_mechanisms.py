"""Pre-scan mechanism checks (records: results/corrected/mechanism_checks.json, two_loop_matched_*.json)."""
import os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); C = os.path.join(ROOT, 'results', 'corrected')
M = json.load(open(os.path.join(C, 'mechanism_checks.json')))
def test_cancellation_formula():
    for n, v in M['a_cancellation'].items(): assert 0.9 < v['ratio'] < 1.1, n     # analytic internal-flip cancellation vs numerical decomposition
def test_lambda5_quadratic_law():
    assert set(M['d_quadratic']) == {'BM1', 'BM2', 'BP1', 'BP3b', 'BP3c'}
    for n, v in M['d_quadratic'].items(): assert v['max_rel_dev'] < 0.01 and v['median_rel_dev'] < 0.005, n    # Br(mu e gamma) is a parabola in m_H^2 - m_A^2 over the whole slice
def test_splitting_shift_is_lambda5_v2():
    for n, v in M['b_lambda5'].items(): lo, hi = v['mH2mA2_shift_per_lambda5_over_v2']; assert abs(lo - 1) < 1e-3 and abs(hi - 1) < 1e-3, n
def test_cba_slope_and_htm_scaling():
    for n, v in M['c_lambda6'].items():
        lo, hi = v['slope_numerical']; f = v['slope_formula']; assert abs(lo - f) < 0.002 and abs(hi - f) < 0.002, n      # c_{beta-alpha} = -lambda6 v^2/(m_H^2 - m_h^2)
        a, b = v['h_tau_mu_over_cba2']; assert 0.4 < a <= b < 0.55, n                                                        # Br(h -> tau mu) ~ c_{beta-alpha}^2
def test_two_loop_matched_shifts_positive_for_all_witnesses():
    for n in ('BM1', 'BM2', 'BP1', 'BP3b', 'BP3c'):
        d = json.load(open(os.path.join(C, 'two_loop_matched_%s.json' % n))); k = [m for m in d if m != '__meta__' and d[m]['complete']]; assert k, n
        for m in k: assert 0.4 < d[m]['min_2loop'] - d[m]['min_production'] < 0.8, (n, m)
def test_vacuum_deep_all_witnesses():
    V = json.load(open(os.path.join(C, 'vacuum_deep.json')))
    assert set(V) == {'BM1', 'BM2', 'BP1', 'BP3b', 'BP3c'}
    for n, v in V.items(): assert v['status'] == 'ok' and v['n_conv'] >= 4000 and v['margin_deepest_minus_VEW'] >= -1e-6 * max(abs(v['V_EW']), 1e-3), n
