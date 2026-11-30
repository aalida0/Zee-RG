"""Pilot measurement of the screen error rates (V5): the chain screen (coarse default-boundary reach + 5-variant certificate at 10 scales/decade) against the fine reference
(13 variants, tree-level boundary, 100 scales/decade, gate2/benchmarks.piece).  Matched prescriptions are NOT part of this measurement.
  accepted sample : stored PASS states of the pilot chains (stratified by chain)  -> P(fine reach < logL | screen accept)       (false-accept rate of the screen)
  rejected sample : states proposed next to accepted ones that the chain gate rejected ONLY because of the coarse cutoff (coarse reach in [logL-1.5, logL))  -> P(fine reach >= logL | screen reject)   (false-negative rate)
Usage: ZEE_CACHE=/tmp/benchcache python3 -W ignore gate2/screen_rates.py PILOT_OUT_DIR OUT.json [NACC=12] [NREJ=12] [LOGL=10]"""
import sys, os, json, glob, time, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026'); os.environ.setdefault('ZEE_CACHE', '/tmp/benchcache'); os.makedirs(os.environ['ZEE_CACHE'], exist_ok=True)
from multiprocessing import Pool


def fine(a):
    x, eta = a; import cert as CE, benchmarks as BMK
    out = {}
    for p in CE.FULL:
        r = BMK.piece(np.array(x, float), np.array(eta, float), p); f = None if r.get('fail') is None else str(r['fail'])
        out[p] = (float(r['log10Lambda']), f, CE.variant_status(f))
    el = [v[0] for v in out.values() if CE.eligible(v[2])]
    return dict(fine_min=min(el) if el else None, complete=len(el) == len(out), variants=out)


def wilson(k, n, z=1.96):
    if n == 0: return (None, None)
    p = k/n; d = 1 + z*z/n; c = (p + z*z/(2*n))/d; h = z*np.sqrt(p*(1 - p)/n + z*z/(4*n*n))/d; return (max(0, c - h), min(1, c + h))


if __name__ == '__main__':
    pdir, out = sys.argv[1], sys.argv[2]; NA = int(sys.argv[3]) if len(sys.argv) > 3 else 12; NR = int(sys.argv[4]) if len(sys.argv) > 4 else 12; logL = float(sys.argv[5]) if len(sys.argv) > 5 else 10.0
    import campaign as C
    rng = np.random.default_rng(5); acc = []; rej = []
    for f in sorted(glob.glob(os.path.join(pdir, 'camp_*.json'))):
        d = json.load(open(f))
        if d['mode'] != 'sample' or d['logL'] < logL: continue
        P = [p for p in d['points'] if p['final_status'] == 'PASS']
        for p in P[::max(1, len(P)//max(1, NA//4))][:max(1, NA//4)]: acc.append(dict(x=p['x'], eta=p['eta'], screen=p['cert']['min'], logL=d['logL'], src=os.path.basename(f)))
        # neighbours rejected only by the coarse cutoff
        for p in P[:3]:
            z0 = np.concatenate([C.tz(np.array(p['x'])), p['eta']])
            for _ in range(60):
                zn = z0 + 0.05*C.SPAN*rng.normal(size=25)*(rng.random(25) < 0.3)
                if np.any(zn < C.LO) or np.any(zn > C.HI): continue
                ok, info, why = C.stage_gate(C.tx(zn), zn[19:], d['logL'], rescaled=True)
                if not ok and why == 'cutoff' and 'Lf' in info and d['logL'] - 1.5 <= C.coarse_reach(info) < d['logL']:
                    rej.append(dict(x=[float(v) for v in C.tx(zn)], eta=[float(v) for v in zn[19:]], screen=float(C.coarse_reach(info)), logL=d['logL'], src=os.path.basename(f)))
    acc = acc[:NA]; rej = rej[:NR]; print('accepted sample', len(acc), 'rejected sample', len(rej), flush=True); t0 = time.time()
    with Pool(2) as P: R = P.map(fine, [(a['x'], a['eta']) for a in acc + rej])
    for a, r in zip(acc + rej, R): a.update(r)
    fa = [a for a in acc if a['complete']]; fr = [a for a in rej if a['complete']]
    k_a = sum(a['fine_min'] < a['logL'] for a in fa); k_r = sum(a['fine_min'] >= a['logL'] for a in fr)
    res = dict(logL=logL, n_accepted=len(fa), false_accept=k_a, false_accept_rate=k_a/max(1, len(fa)), false_accept_ci95=wilson(k_a, len(fa)),
               n_rejected=len(fr), false_negative=k_r, false_negative_rate=k_r/max(1, len(fr)), false_negative_ci95=wilson(k_r, len(fr)),
               incomplete_fine=len(acc) + len(rej) - len(fa) - len(fr), seconds=time.time() - t0, accepted=acc, rejected=rej,
               note='chain screen vs fine tree-level reference (13 variants, 100/decade); matched prescriptions not included; samples are small, intervals are Wilson 95%')
    json.dump(res, open(out, 'w'), indent=1, default=float); print({k: res[k] for k in res if k not in ('accepted', 'rejected')})
