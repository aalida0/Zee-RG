"""(v2: staged.)  From-scratch global search of the production statistic (pre-scan item 1).  Quasi-random (Sobol) starts over the whole fit box -- NOT perturbations of archived minima -- each polished by least_squares with the
production residuals (refit_hw.run).  the 8 scalar parameters are sampled uniformly in [LO,HI] (Sobol); the 11 Yukawa entries are first fitted to the neutrino data and sum m_nu alone (cheap stage, 3 random starts, arcsinh coordinate), then the full 22-parameter fit is run from there, the three free quartics lambda7,8,10 in [-EB,EB].
Resumable: each finished start is appended to OUT.partial.   Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/global_search.py OUT.json N SEED"""
import sys, os, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import refit_hw as RH
from zee import hgmodel as H
from scipy.stats import qmc
from multiprocessing import Pool
from scipy.optimize import least_squares
def stageA(a):
    """cheap Yukawa fit (Gaussian oscillation pulls + sum m_nu only; the NuFIT-table chi2 has plateaus and does not converge from random starts) at a sampled scalar point, 3 random Yukawa starts; the best goes to the full production least-squares polish (RH.run)"""
    i, zs, w, rs = a; rng = np.random.default_rng(rs); lim = H.BOUNDS['sum_m'][0] / H.BOUNDS['sum_m'][1]; t_ = H.OSC[RH.ORD]; best = None
    def res(zy):
        x = RH.tx(np.concatenate([zy, zs])); sc = H.scalar_sector(x); f, Y = H.unpack(x)
        M = H.N.mnu_hg_leading(f, H.M_LEP, Y, sc['tb'], sc['m1'], sc['m2'], sc['mu']); o = H.N.oscillation_observables(M, RH.ORD)
        dd = (o['delta_deg'] - t_['d'][0] + 180.) % 360. - 180.
        return np.array([(o['s12sq'] - t_['s12'][0]) / t_['s12'][1], (o['s13sq'] - t_['s13'][0]) / t_['s13'][1], (o['s23sq'] - t_['s23'][0]) / t_['s23'][1],
                         (o['dm21_eV2'] - t_['dm21'][0]) / t_['dm21'][1], (o['dm3l_eV2'] - t_['dm3'][0]) / t_['dm3'][1], dd / t_['d'][1], float(np.sum(o['masses_eV'])) / lim])
    for _ in range(3):
        z0 = rng.uniform(-RH.ZM, RH.ZM, 11)
        try:
            r = least_squares(res, z0, bounds=(RH.LO[:11], RH.HI[:11]), max_nfev=400)
            if np.all(np.isfinite(r.fun)) and (best is None or r.cost < best.cost): best = r
        except Exception: pass
    if best is None: return dict(seed=i, chi2=float('inf'), err='stageA failed')
    out = RH.run((i, np.concatenate([best.x, zs]), w)); out['stageA_cost'] = float(best.cost); return out
if __name__ == '__main__':
    out, N, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); part = out + '.partial'
    lo = np.concatenate([RH.LO, [-RH.EB] * 3]); hi = np.concatenate([RH.HI, [RH.EB] * 3])
    U = qmc.Sobol(22, scramble=True, seed=seed).random(16 * 1024 if N <= 1024 else 16 * N); Z = lo + U * (hi - lo)
    ok = np.array([H.scalar_sector(RH.tx(np.concatenate([np.full(11, 1e-3), z[11:19]])))['pen'] == 0.0 for z in Z]); Z = Z[ok][:N]   # rejection: zero stability/perturbativity penalty of the scalar sector
    assert len(Z) == N, 'not enough admissible scalar samples'; print('admissible scalar samples kept', len(Z), 'of', len(ok), flush=True)
    done = set(); R = []
    if os.path.exists(part):
        for l in open(part): r = json.loads(l); R.append(r); done.add(r['seed'])
    jobs = [(i, Z[i, 11:19], Z[i, 19:], seed * 100003 + i) for i in range(N) if i not in done]; t0 = time.time(); print('jobs', len(jobs), 'already', len(done), flush=True)
    with Pool(2) as P, open(part, 'a') as fh:
        for r in P.imap_unordered(stageA, jobs):
            R.append(r); fh.write(json.dumps(r) + '\n'); fh.flush()
    R = sorted([r for r in R if np.isfinite(r['chi2'])], key=lambda r: r['chi2'])
    json.dump(dict(best=R[0], all=R, n=N, seed=seed, seconds=time.time() - t0, provenance=H.provenance(), note='from-scratch Sobol starts, production statistic'), open(out, 'w'), indent=1)
    print('done', round(time.time() - t0), 'best', R[0]['chi2'], 'top10', [round(r['chi2'], 3) for r in R[:10]], flush=True)
