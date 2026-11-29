"""Feasible reference witness R_screen: the V2 constrained polish (ref_v2.py) with the screen-level theory conditions added as exact-penalty hinges: the quartic form bounded from below at the
matching scale (min V_red >= VMARGIN), tree-level unitarity at the start (unit_max <= 8 pi), and the b->s gamma cut.  The point is then run through the FULL screen gate (accept.accept: hard limits,
H+-W-+gamma variants, Drell-Yan, HiggsBounds/Signals, h->l tau, bs gamma, vacuum search, RG start).  A point that fails any cut is not a witness.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/ref_witness.py OUT.json [NSTART]"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
import refit_hw as RH
import accept as AC
from zee import hgmodel as H, bfb2, flavour as FL, vac

from multiprocessing import Pool
VMARGIN = 0.02; W = 30.0
ETA = lambda w: np.array([w[3], w[0], w[1], w[4], w[2], w[5]])   # free quartics (l2, l7, l8, l9, l10, lh): l2, l9, lh enter only the vacuum/RG conditions, not chi2_acc


def run(a):
    seed, z0, w0 = a
    def resid(p):
        x = RH.tx(p[:19]); eta = ETA(p[19:]); e = H.evaluate(list(x), RH.ORD, eta=eta); c = AC.quartics(e['sc'], eta)
        v = bfb2.min_vred(c, refine=2); um = vac.unit_max(c); bp = FL.bsg_pull(e['sc'])
        extra = [W * max(0.0, VMARGIN - v), W * max(0.0, um - 7.5 * np.pi) / 8, W * max(0.0, abs(bp) - 0.95 * FL.BSG_NSIGMA)]
        return np.concatenate([e['res_acc'], extra])
    try:
        from scipy.optimize import least_squares
        r = least_squares(resid, np.concatenate([z0, w0]), bounds=(np.concatenate([RH.LO, [-RH.EB] * 3 + [-RH.EB, -RH.EB, 0.0]]), np.concatenate([RH.HI, [RH.EB] * 6])),
                          max_nfev=int(os.environ.get('NFEV', 250)), x_scale=np.concatenate([RH.XS, [0.5] * 6]))
        x = RH.tx(r.x[:19]); eta = ETA(r.x[19:]); e = H.evaluate(list(x), RH.ORD, eta=eta)
        return dict(seed=seed, chi2=float(e['chi2_acc']), x=x.tolist(), eta=eta.tolist())
    except Exception as ex:
        return dict(seed=seed, chi2=float('inf'), err=str(ex))


if __name__ == '__main__':
    out = sys.argv[1]; ns = int(sys.argv[2]) if len(sys.argv) > 2 else 5
    base = json.load(open(os.path.join(ROOT, 'results', 'v2', 'ref_polish.json')))['all'][:ns]
    jobs = [(i, np.clip(RH.tz(np.asarray(b['x'], float)[:19]), RH.LO, RH.HI), np.append(np.clip(np.asarray(b['eta'])[[1, 2, 4]], -RH.EB, RH.EB), [0.2, 0.2, 0.3])) for i, b in enumerate(base)]
    with Pool(2) as P: R = P.map(run, jobs)
    for b, r in zip(base, R): r['start'] = b['start']
    json.dump(dict(all=R, note='R_screen candidates: V2 chi2_acc polish with BFB/unitarity/bsgamma hinges; run accept.accept before calling any of them a witness'), open(out, 'w'), indent=1)
    print([(r['start'], round(r['chi2'], 3)) for r in R], flush=True)
