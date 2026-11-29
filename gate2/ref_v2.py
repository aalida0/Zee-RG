"""Preliminary reference of the V2 statistic: constrained least-squares polish (chi2_acc + exact-penalty hinges of the hard cuts) from the archived benchmarks and the top points of the Sobol search.
An UPPER bound on min chi2_acc over the hard-cut region (not a certified minimum).  Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/ref_v2.py OUT.json SEARCH.json"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
import refit_hw as RH
from multiprocessing import Pool
if __name__ == '__main__':
    out, srch = sys.argv[1], sys.argv[2]; starts = []
    for k, d in json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_polished.json'))).items():
        if isinstance(d, dict) and 'x' in d: starts.append((k, d['x'], d['eta']))
    for r in json.load(open(srch))['all'][:6]: starts.append(('S%d' % r['seed'], r['x'], r['eta']))
    jobs = []
    for i, (k, x, eta) in enumerate(starts):
        z = np.clip(RH.tz(np.asarray(x, float)[:19]), RH.LO, RH.HI); w = np.clip(np.asarray(eta)[[1, 2, 4]], -RH.EB, RH.EB); jobs.append((i, z, w))
    with Pool(2) as P: R = P.map(RH.run, jobs)
    for (k, _, _), r in zip(starts, R): r['start'] = k
    R = sorted([r for r in R if np.isfinite(r['chi2'])], key=lambda r: r['chi2'])
    json.dump(dict(best=R[0], all=R, note='V2 chi2_acc, preliminary upper bound (polish from benchmarks and Sobol-search top points)'), open(out, 'w'), indent=1)
    print([(r['start'], round(r['chi2'], 3)) for r in R], flush=True)
