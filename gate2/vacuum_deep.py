"""Large multistart vacuum check of the witnesses (pre-scan item 5).  The same potential and starts as zee/vac.global_search (10 real fields: both doublets and the charged singlet, so charge-breaking directions are included), with 4000 starts instead of 80 and the converged stationary values collected.
Output results/corrected/vacuum_deep.json: per witness the status, convergence counts, EW vacuum value, deepest value found and the distinct converged minima (within 1e-6 relative).  A search, not a proof of global minimality.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/vacuum_deep.py [NSTART] [SEED]"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from scipy.optimize import minimize
from zee import hgmodel as H, vac
import accept as AC
N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000; seed = int(sys.argv[2]) if len(sys.argv) > 2 else 7; V = 246.22
B = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json'))); B.update(json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_BP3b.json')))); out = {}
for n in ('BM1', 'BM2', 'BP1', 'BP3b', 'BP3c'):
    x = np.array(B[n]['x']); eta = np.array(B[n]['eta']); sc = H.evaluate(list(x), 'NO', eta=eta)['sc']; c = AC.quartics(sc, eta); l1, l3, l6, l8 = c[0], c[2], c[5], c[7]
    args = (c, -l1 / 2, (sc['MHp']**2 - 0.5 * V**2 * l3) / V**2, l6 / 2, (sc['M33']**2 - 0.5 * V**2 * l8) / V**2, sc['mu'] / V); vew = -l1 / 8; tol = 1e-6 * max(abs(vew), 1e-3)
    rng = np.random.default_rng(seed); vals = []; nfail = 0; deepest = np.inf
    for p0 in vac._starts(rng, N):
        with np.errstate(all='ignore'): r = minimize(vac.vgrad, p0, args=args, jac=True, method='L-BFGS-B', options={'maxiter': 3000, 'gtol': 1e-7, 'ftol': 1e-15})
        if not np.isfinite(r.fun) or not np.all(np.isfinite(r.x)) or np.abs(r.jac).max() >= 1e-5: nfail += 1; continue
        vals.append(float(r.fun)); deepest = min(deepest, float(r.fun))
    vals = np.sort(np.array(vals)); distinct = []
    for v in vals:
        if not distinct or abs(v - distinct[-1][0]) > 1e-6 * max(abs(v), 1e-3): distinct.append([float(v), 1])
        else: distinct[-1][1] += 1
    out[n] = dict(n=N, n_conv=int(len(vals)), n_fail=int(nfail), V_EW=float(vew), deepest=float(deepest), margin_deepest_minus_VEW=float(deepest - vew), status='deeper' if deepest < vew - tol else 'ok', distinct_minima=distinct[:12], n_distinct=len(distinct), seed=seed)
    print(n, out[n]['status'], 'conv %d/%d' % (len(vals), N), 'V_EW %.5g deepest %.5g' % (vew, deepest), 'distinct', len(distinct), flush=True)
json.dump(out, open(os.path.join(ROOT, 'results', 'corrected', 'vacuum_deep.json'), 'w'), indent=1)
