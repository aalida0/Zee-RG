"""Benchmark of the neutrino-informed linear-inversion seeds against random multistart for the cheap Yukawa stage (oscillation data + sum m_nu), at fixed scalar sector.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/seed_benchmark.py OUT.json NPOINTS SEED"""
import sys, os, json, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import refit_hw as RH
from zee import hgmodel as H, seeds as S, neutrino as N
from scipy.optimize import least_squares
from scipy.stats import qmc


def resid(zy, sc):
    x = RH.tx(np.concatenate([zy, np.zeros(8)])); f, Y = H.unpack(x)
    M = N.mnu_hg_leading(f, H.M_LEP, Y, sc['tb'], sc['m1'], sc['m2'], sc['mu']); o = N.oscillation_observables(M, 'NO'); t = H.OSC['NO']
    dd = (o['delta_deg'] - t['d'][0] + 180.) % 360. - 180.
    return np.array([(o['s12sq'] - t['s12'][0]) / t['s12'][1], (o['s13sq'] - t['s13'][0]) / t['s13'][1], (o['s23sq'] - t['s23'][0]) / t['s23'][1],
                     (o['dm21_eV2'] - t['dm21'][0]) / t['dm21'][1], (o['dm3l_eV2'] - t['dm3'][0]) / t['dm3'][1], dd / t['d'][1], float(np.sum(o['masses_eV'])) / (H.GEN_SUMM)])


def fit(z0, sc):
    t0 = time.time()
    try: r = least_squares(lambda z: resid(z, sc), z0, bounds=(RH.LO[:11], RH.HI[:11]), max_nfev=400); return float(2 * r.cost), r.nfev, time.time() - t0
    except Exception: return float('inf'), 0, time.time() - t0


if __name__ == '__main__':
    out, NP, seed = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); rng = np.random.default_rng(seed)
    lo = np.concatenate([RH.LO[11:19]]); hi = RH.HI[11:19]; U = qmc.Sobol(8, scramble=True, seed=seed).random(4096); Z = lo + U * (hi - lo); rows = []
    for z in Z:
        sc = H.scalar_sector(RH.tx(np.concatenate([np.full(11, 1e-3), z])))
        if sc['pen'] != 0: continue
        zs = z; best = None
        # (a) random multistart, 3 starts (as in the production cheap stage)
        ra = [fit(rng.uniform(-RH.ZM, RH.ZM, 11), sc) for _ in range(3)]
        # (b) seeds: f random in a log box, linear inversion for Y2, best 3 seeds by oscillation chi^2 -> same LSQ
        t0 = time.time(); cands = []
        for _ in range(8):
            f = np.zeros((3, 3), complex); fv = rng.uniform(-3e-5, 3e-5, 2); f[0, 2], f[1, 2] = fv; f -= f.T
            for s in S.seeds(f, sc, rng, 400, ybox=0.1)[:2]: cands.append((s['chi_osc'], fv, s['y']))
        cands.sort(key=lambda c: c[0]); ts = time.time() - t0
        rb = [fit(RH.tz(np.concatenate([np.concatenate([c[1], c[2]])])) if False else np.clip(np.arcsinh(np.concatenate([c[1], c[2]]) / RH.S0), RH.LO[:11], RH.HI[:11]), sc) for c in cands[:3]]
        rows.append(dict(a=[min(r[0] for r in ra), sum(r[2] for r in ra), sum(r[1] for r in ra)], b=[min([r[0] for r in rb] or [np.inf]), ts + sum(r[2] for r in rb), sum(r[1] for r in rb)], nseed=len(cands)))
        print(rows[-1], flush=True)
        if len(rows) >= NP: break
    json.dump(rows, open(out, 'w'), indent=1)
