"""Corrected-statistic multistart refit with independent starts (V14 P0).  Batches (each written to results/refit_ms_<tag>.json):
  A: starts from the NA archived points with lowest corrected chi2 (different region/seeds from the 21 stored minima);   B: NB wide random perturbations (PSC) of the 21 stored minima, seed SEED.
Usage: ZEE_INPUTS=modern2026 python3 gate2/refit_multistart.py A 24 | B 24 [PSC] [SEED]       (NO ordering, |lambda_{7,8,10}|<=ETA_BOX)"""
import sys, os, json, time, pickle, numpy as np
sys.argv_save = sys.argv[:]; ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
import refit_hw as RH
from zee import hgmodel as H
from multiprocessing import Pool
if __name__ == '__main__':
    mode, n = sys.argv[1], int(sys.argv[2]); psc = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5; seed = int(sys.argv[4]) if len(sys.argv) > 4 else 7
    jobs = []; rng = np.random.default_rng(seed)
    if mode == 'A':
        rec = json.load(open(os.environ.get('A_FILE', os.path.join(ROOT, 'results', 'prod1', 'reeval_corrected_all.json'))))['records']   # start points only (the objective is recomputed by the fit); rec = sorted([r for r in rec if np.isfinite(r['chi2_new'])], key=lambda r: r['chi2_new'])[:n]
        for r in rec:
            z = np.clip(RH.tz(np.array(r['x'], float)), RH.LO, RH.HI); w = np.clip(np.array(r['eta'])[[1, 2, 4]], -RH.EB, RH.EB); jobs.append((len(jobs), z, w))
    elif mode == 'P':   # polish: restart (with a larger NFEV) from the n lowest points of every batch in POOL_DIR (default results/) and of the local refit; the pooled points are RE-EVALUATED under the active inputs before ranking
        import glob; pool = []; PD = os.environ.get('POOL_DIR', os.path.join(ROOT, 'results'))
        for f in sorted(glob.glob(os.path.join(PD, 'refit_ms_*.json'))): pool += json.load(open(f))['all'][:n]
        if os.environ.get('POOL_EXTRA', '1') == '1': pool += json.load(open(os.path.join(ROOT, 'results', 'refit_hw_cT2_all.json')))['all'][:n]
        pool = [(float(H.evaluate(list(r['x']), RH.ORD, eta=list(r['eta']))['chi2']), r) for r in pool]
        for c, r in sorted(pool, key=lambda t: t[0])[:3 * n]:
            z = np.clip(RH.tz(np.array(r['x'], float)), RH.LO, RH.HI); w = np.clip(np.array(r['eta'])[[1, 2, 4]], -RH.EB, RH.EB); jobs.append((len(jobs), z, w))
    else:
        d = pickle.load(open(os.path.join(ROOT, 'results', 'refit_corrected.pkl'), 'rb')); st = [np.asarray(a[1], float) for a in d['NO_all']]
        for k in range(n):
            x = st[k % len(st)]; z = np.clip(RH.tz(x), RH.LO, RH.HI); w = np.clip(np.array(d['eta_min'])[[1, 2, 4]], -RH.EB, RH.EB)
            jobs.append((len(jobs), np.clip(z + rng.normal(0, 1, 19)*RH.XS*psc, RH.LO, RH.HI), rng.uniform(-RH.EB, RH.EB, 3)))
    t0 = time.time(); print('jobs', len(jobs), flush=True)
    with Pool(2) as P: R = list(P.imap_unordered(RH.run, jobs))
    R = sorted([r for r in R if np.isfinite(r['chi2'])], key=lambda r: r['chi2'])
    tag = os.environ.get('TAG') or '%s%s' % (mode, '' if mode in ('A', 'P') else '_psc%g_s%d' % (psc, seed))     # set TAG to a unique name per box/seed/iteration: a default tag is overwritten by the next run of the same mode
    od = os.environ.get('OUT_DIR', os.path.join(ROOT, 'results')); os.makedirs(od, exist_ok=True); fn = os.path.join(od, 'refit_ms_%s.json' % tag)
    assert not os.path.exists(fn) or os.environ.get('OVERWRITE') == '1', 'refusing to overwrite %s (set TAG or OVERWRITE=1)' % fn
    json.dump(dict(best=R[0], all=R, mode=mode, n=len(jobs), seconds=time.time() - t0, provenance=H.provenance(), env={k: os.environ.get(k) for k in ('NFEV', 'ETA_BOX', 'ORD', 'ZEE_INPUTS', 'ZEE_STU', 'ZEE_Z95', 'ZEE_SUMM_LIMIT', 'POOL_DIR', 'A_FILE')}), open(fn, 'w'), indent=1)
    print('done %.0fs' % (time.time() - t0), 'best', R[0]['chi2'], 'top5', [round(r['chi2'], 3) for r in R[:5]], flush=True)
