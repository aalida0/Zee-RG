"""Numerical checks of the analytic mechanisms (pre-scan item 4); writes results/corrected/mechanism_checks.json.
(a) H-A cancellation.  With the tau in the loop the internal-flip amplitude of a neutral scalar S is  A_S ~ +-(m_tau/m_S^2)[ln(m_S^2/m_tau^2) - 3/2],  the two signs belonging to the scalar and the pseudoscalar, so the sum is the difference
    g(m_H^2) - g(m_A^2),  g(m^2) = [ln(m^2/m_tau^2) - 3/2]/m^2,  and  C = |g(m_H^2) - g(m_A^2)| / (|g(m_H^2)| + |g(m_A^2)|)  ~  (m_H - m_A)/m * (L - 5/2)/(L - 3/2), L = ln(m^2/m_tau^2).   Compared with C_internal_HA of results/corrected/dipole_interference.json.
(b) lambda5 scaling.  m_H^2 - m_A^2 = lambda5 v^2 (alignment), so a shift d of lambda5 shifts the squared-mass splitting by d v^2, and Br(mu e gamma) ~ (m_H^2 - m_A^2)^2 when the H-A residual dominates: ratio test against the slices.
(c) lambda6.  c_{beta-alpha} = -Z6 v^2/(m_H^2 - m_h^2) with Z6 = lambda6: slope test against the slices.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/mechanism_checks.py"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from zee import hgmodel as H
MT, V, MH = 1.77686, 246.22, 125.5
g = lambda m2: (np.log(m2 / MT**2) - 1.5) / m2
B = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json'))); B.update(json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_BP3b.json'))))
DI = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'dipole_interference.json')))
out = dict(a_cancellation={}, b_lambda5={}, c_lambda6={})
for n in ('BM1', 'BM2', 'BP1', 'BP3c'):
    sc = H.evaluate(list(B[n]['x']), 'NO', eta=np.array(B[n]['eta']))['sc']; mH2, mA2 = sc['mH']**2, sc['mA']**2; m = 0.5 * (sc['mH'] + sc['mA']); L = np.log(m**2 / MT**2)
    Ca = abs(g(mH2) - g(mA2)) / (abs(g(mH2)) + abs(g(mA2))); Cs = abs(sc['mH'] - sc['mA']) / m * (L - 2.5) / (L - 1.5)
    out['a_cancellation'][n] = dict(mH=sc['mH'], mA=sc['mA'], C_analytic=float(Ca), C_series=float(Cs), C_numerical=float(DI[n]['C_internal_HA']), ratio=float(Ca / DI[n]['C_internal_HA']), lam5_v2=float(B[n]['x'][16] * V**2), mH2_minus_mA2=float(mH2 - mA2))
sl = {}
for f in ('physics_slices.json', 'physics_slices_others.json'):
    p = os.path.join(ROOT, 'results', 'corrected', f)
    if os.path.exists(p): sl.update({k: v for k, v in json.load(open(p)).items() if k != '__meta__'})
for n, S in sl.items():
    r = S['lambda5']; d0 = min(r, key=lambda t: abs(t['delta'])); s0 = d0['mH']**2 - d0['mA']**2
    pred = [((t['mH']**2 - t['mA']**2) / s0)**2 for t in r]; rat = [t['mu_e_g'] / d0['mu_e_g'] for t in r]; ok = [i for i, t in enumerate(r) if abs(t['mH'] - t['mA']) > 3.0 * 0 + 0 and abs(pred[i]) > 0.05]
    # splitting shift per unit lambda5 versus v^2
    dm = [(t['mH']**2 - t['mA']**2 - s0) / t['delta'] / V**2 for t in r if abs(t['delta']) > 1e-9]
    out['b_lambda5'][n] = dict(mH2mA2_shift_per_lambda5_over_v2=[float(min(dm)), float(max(dm))], Br_ratio_vs_splitting2=[dict(delta=t['delta'], br_ratio=float(a), splitting2_ratio=float(b)) for t, a, b in zip(r, rat, pred) if t['delta'] in (-0.3, -0.1, 0.1, 0.3)])
    r6 = S['lambda6']; d6 = min(r6, key=lambda t: abs(t['delta']))
    slope = [(t['cba'] - d6['cba']) / t['delta'] for t in r6 if abs(t['delta']) > 1e-9 and abs(t['delta']) <= 0.1]; pred6 = -V**2 / (d6['mH']**2 - MH**2)
    out['c_lambda6'][n] = dict(slope_numerical=[float(min(slope)), float(max(slope))], slope_formula=float(pred6), h_tau_mu_over_cba2=[float(min(t['h_tau_mu'] / t['cba']**2 for t in r6 if abs(t['cba']) > 0.01)), float(max(t['h_tau_mu'] / t['cba']**2 for t in r6 if abs(t['cba']) > 0.01))])
# (d) quadratic structure: both chiral amplitudes are linear in s = (m_H^2 - m_A^2)/v^2 (the cancelling H-A piece) plus a constant, so Br(s) = alpha s^2 + beta s + gamma (a sum of two squares of linear forms); fitted by weighted linear least squares (weights 1/Br).
out['d_quadratic'] = {}
for n, S in sl.items():
    r = S['lambda5']; sv = np.array([t['mH']**2 - t['mA']**2 for t in r]) / V**2; y = np.array([t['mu_e_g'] for t in r]); A = np.stack([sv**2, sv, np.ones_like(sv)], 1)
    q = np.linalg.lstsq(A / y[:, None], np.ones_like(y), rcond=None)[0]; mod = A @ q; rel = np.abs(mod / y - 1); sv0 = -q[1] / (2 * q[0]); gmin = q[2] - q[1]**2 / (4 * q[0])
    out['d_quadratic'][n] = dict(alpha=float(q[0]), beta=float(q[1]), gamma=float(q[2]), max_rel_dev=float(rel.max()), median_rel_dev=float(np.median(rel)), vertex_s_over_v2=float(sv0), vertex_inside_slice=bool(sv.min() <= sv0 <= sv.max()), Br_at_vertex_fit=float(gmin), grid_min_Br=float(y.min()))
    print('(d)', n, 'quadratic fit: median rel dev %.3f max %.3f; vertex s/v^2=%.4f inside=%s, fitted min Br %.1e, grid min %.1e' % (np.median(rel), rel.max(), sv0, sv.min() <= sv0 <= sv.max(), gmin, y.min()))
json.dump(out, open(os.path.join(ROOT, 'results', 'corrected', 'mechanism_checks.json'), 'w'), indent=1)
for k in out['a_cancellation']: print('(a)', k, {a: round(b, 4) for a, b in out['a_cancellation'][k].items()})
for k, v in out['b_lambda5'].items(): print('(b)', k, v['mH2mA2_shift_per_lambda5_over_v2'], [(d['delta'], round(d['br_ratio'], 3), round(d['splitting2_ratio'], 3)) for d in v['Br_ratio_vs_splitting2']])
for k, v in out['c_lambda6'].items(): print('(c)', k, [round(a, 4) for a in v['slope_numerical']], round(v['slope_formula'], 4), [round(a, 3) for a in v['h_tau_mu_over_cba2']])
