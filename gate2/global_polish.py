"""Iterated polishing (restart least_squares from its own output, larger NFEV) of the top K local minima of a from-scratch global search; output = distinct minima after polishing.
Usage: ZEE_INPUTS=modern2026 NFEV=3000 python3 -W ignore gate2/global_polish.py IN.json OUT.json K ITERS"""
import sys, os, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026'); os.environ.setdefault('NFEV', '3000')
import refit_hw as RH
from multiprocessing import Pool
def chain(a):
    k, r0, iters = a; r = r0; hist = [r0['chi2']]
    for _ in range(iters):
        z = np.clip(RH.tz(np.array(r['x'], float)), RH.LO, RH.HI); w = np.clip(np.array(r['eta'])[[1, 2, 4]], -RH.EB, RH.EB)
        n = RH.run((k, z, w))
        if not np.isfinite(n['chi2']) or n['chi2'] >= r['chi2'] - 1e-6: break
        r = n; hist.append(n['chi2'])
    r = dict(r); r['hist'] = hist; r['k'] = k; return r
if __name__ == '__main__':
    inp, out, K, IT = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]); src = json.load(open(inp))['all'][:K]; t0 = time.time()
    with Pool(2) as P: R = list(P.imap_unordered(chain, [(i, r, IT) for i, r in enumerate(src)]))
    R = sorted(R, key=lambda r: r['chi2']); json.dump(dict(best=R[0], all=R, K=K, iters=IT, seconds=time.time() - t0), open(out, 'w'), indent=1)
    print('done', round(time.time() - t0), [(round(r['hist'][0], 2), round(r['chi2'], 3)) for r in R[:12]], flush=True)
