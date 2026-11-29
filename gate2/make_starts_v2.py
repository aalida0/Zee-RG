"""V2 pilot starts.  Inputs: polished points (JSON with 'all': [{x, eta, chi2, ...}], e.g. results/v2/ref_polish.json or gate2/global_search.py outputs).
The quartics lambda_2, lambda_9, lambda_h do not enter any measured quantity or hard cut (only the RG evolution), and the polish leaves them at the box edge (0), where the
boundedness test at the start fails (V5 strict lambda_h).  For each polished point a small grid of these three quartics is tried, the one with the largest coarse start scale is taken,
and the point is kept only if the COMPLETE gate (accept.accept: HiggsTools, vacuum search) returns PASS.  Points are deduplicated by their physical parameters.
Usage: python3 -W ignore gate2/make_starts_v2.py OUT.json IN1.json [IN2.json ...]   (env: MAXDC chi2 window above the reference, default 3.84)"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import accept as AC, lmax2 as L
from zee import hgmodel as H
GRID = [(0.2, 0.2, 0.3), (0.05, 0.05, 0.1), (0.5, 0.5, 0.5), (1.0, 1.0, 1.0), (0.2, 0.2, 1.0), (0.5, 0.05, 0.3), (0.05, 0.5, 0.3)]


def best_rg_quartics(x, eta):
    best = None
    for l2, l9, lh in GRID:
        e = np.array(eta, float); e[0], e[3], e[5] = l2, l9, lh
        ev = H.evaluate(list(x), 'NO', eta=e); sc = ev['sc']; c = AC.quartics(sc, e)
        Lf, why = L.lam_valid(c, np.log(min(sc['m1'], sc['mA'], sc['mH'])), -sc['tb'], status=True)
        if why in ('nonfinite', 'unitarity@start', 'BFB@start', 'yukawa@start'): continue
        if best is None or Lf > best[0]: best = (float(Lf), e)
    return best


if __name__ == '__main__':
    out = sys.argv[1]; ref = json.load(open(os.path.join(ROOT, 'results', 'v2', 'ref_polish.json')))['best']['chi2']
    dc = float(os.environ.get('MAXDC', 3.84)); pts = []
    for f in sys.argv[2:]:
        d = json.load(open(f)); pts += [dict(r, src=os.path.basename(f)) for r in d['all'] if np.isfinite(r.get('chi2', np.inf)) and r['chi2'] <= ref + dc + 1.0]
    pts.sort(key=lambda r: r['chi2']); res = []; seen = []
    for r in pts:
        x = np.array(r['x'], float); key = np.concatenate([x[11:19], np.log10(np.abs(x[:11]) + 1e-8)])
        if any(np.abs(key - k).max() < 1e-3 for k in seen): continue
        b = best_rg_quartics(x, r['eta'])
        a = None if b is None else AC.accept(x, b[1], ref, logL=None, collider=True, n_vac=80)
        st = 'no valid RG quartics' if b is None else a['status'] + ' %s' % (a.get('failed_cuts'),)
        print('%s chi2 %.4f -> %s' % (r.get('start', r.get('seed')), r['chi2'], st), flush=True)
        if a is not None and a['status'] == 'PASS':
            seen.append(key); res.append(dict(name='%s_%s' % (r['src'], r.get('start', r.get('seed'))), x=list(map(float, x)), eta=list(map(float, b[1])), chi2=float(a['chi2']), Lf_start=b[0]))
    json.dump(res, open(out, 'w'), indent=1); print(len(res), 'valid starts')
