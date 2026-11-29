"""One-parameter slices at fixed Yukawa couplings (V17, physics section): for a benchmark, shift one quartic (lambda3, lambda4, lambda5 or lambda6; the neutral and charged spectrum and c_{beta-alpha} follow from it) and record chi2 (margin
to the fixed reference + 3.84), the LFV rates, the spectrum, c_{beta-alpha} and the default-variant tree-level reach log10(Lambda) with the starting boundedness margin.  Local slices, not allowed regions; Yukawas f, Y2 are held fixed, so the
neutrino fit changes with the spectrum and chi2 shows it.  Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/physics_slices.py OUT.json [NAME ...]   (2 worker processes)"""
import sys, os, json, numpy as np
from multiprocessing import Pool
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import benchmarks as BMK
from zee import hgmodel as H
IDX = {'lambda3': 15, 'lambda5': 16, 'lambda6': 17, 'lambda4': 18}; GRID = np.round(np.arange(-0.30, 0.3001, 0.02), 10)
def job(a):
    name, par, d, x, eta = a; x = np.array(x, float).copy(); x[IDX[par]] += d
    try:
        e = H.evaluate(list(x), 'NO', eta=np.array(eta)); sc = e['sc']; o = e['obs']
        rec = dict(delta=float(d), chi2=float(e['chi2']), mu_e_g=float(o['mu_e_g']), tau_mu_g=float(o['tau_mu_g']), h_tau_mu=float(o['h_tau_mu']), mH=float(sc['mH']), mA=float(sc['mA']), m1=float(sc['m1']), m2=float(sc['m2']), cba=float(sc['cba']))
        try: p = BMK.piece(x, np.array(eta), 'default'); rec.update(log10Lambda=float(p['log10Lambda']), fail=str(p['fail']), min_bfb=(None if p['min_bfb'] is None else float(p['min_bfb'])))
        except Exception as ex: rec.update(log10Lambda=None, fail='error: %s' % ex)
    except Exception as ex: rec = dict(delta=float(d), error=str(ex))
    return name, par, rec
if __name__ == '__main__':
    out = sys.argv[1]; names = sys.argv[2:] or ['BM1', 'BP3c']; B = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json'))); B.update(json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_BP3b.json'))))   # BP3b: variant witness
    cmin = json.load(open(os.path.join(ROOT, 'results', 'refit_reference_corrected.json')))['best']['chi2']
    jobs = [(n, p, float(d), list(B[n]['x']), list(B[n]['eta'])) for n in names for p in IDX for d in GRID]
    res = {n: {p: [] for p in IDX} for n in names}
    part = out + '.partial'; done = set()
    if os.path.exists(part):
        for l in open(part):
            n, p, r = json.loads(l); res[n][p].append(r); done.add((n, p, round(r['delta'], 10)))
    jobs = [j for j in jobs if (j[0], j[1], round(j[2], 10)) not in done]
    with Pool(2) as P, open(part, 'a') as fh:
        for n, p, r in P.imap_unordered(job, jobs, chunksize=1):
            res[n][p].append(r); fh.write(json.dumps(BMK.clean([n, p, r]) if hasattr(BMK, 'clean') else [n, p, r]) + '\n'); fh.flush()
    for n in names:
        for p in IDX: res[n][p].sort(key=lambda r: r['delta'])
    res['__meta__'] = dict(chi2_ref=cmin, chi2_limit=cmin + 3.84, grid=[float(g) for g in GRID], zee_inputs=os.environ.get('ZEE_INPUTS'), note='default-variant tree reach only; Yukawas fixed; local slices')
    json.dump(BMK.clean(res) if hasattr(BMK, 'clean') else res, open(out, 'w'), indent=1); print('wrote', out)
