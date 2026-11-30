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
VL = [0.0, 0.1, 0.3, 0.6, 1.0, 1.5, 2.5]; VH = [0.02, 0.1, 0.3, 0.6, 1.0, 2.0, 3.0]      # lambda_2, lambda_9 and lambda_h grids (343 combinations)


def best_rg_quartics(x, eta):
    """maximise the CHAIN's coarse start score (minimum of the default and the x1.1 / x0.9 rescaled boundaries, as gate2/campaign.coarse_reach) over the three RG-only quartics
    (they enter no measured quantity and no hard cut); the start scale of a point is bounded by the remaining quartics, which are fixed by the spectrum.  Returns the candidates sorted by decreasing score: [(score, eta, components)]."""
    import itertools
    allc = []
    for l2, l9, lh in itertools.product(VL, VL, VH):
        e = np.array(eta, float); e[0], e[3], e[5] = l2, l9, lh
        ev = H.evaluate(list(x), 'NO', eta=e); sc = ev['sc']; c = AC.quartics(sc, e); t0 = np.log(min(sc['m1'], sc['mA'], sc['mH']))
        Lf, why = L.lam_valid(c, t0, -sc['tb'], status=True)
        if why in ('nonfinite', 'unitarity@start', 'BFB@start', 'yukawa@start'): continue
        sco = [Lf]
        for kq in (1.1, 0.9):
            Lk, wk = L.lam_valid(c*kq, t0, -sc['tb'], status=True)
            if wk in ('nonfinite', 'unitarity@start', 'BFB@start', 'yukawa@start'): Lk = -1.0
            sco.append(Lk)
        m = float(min(sco))
        allc.append((m, e, dict(default=float(Lf), q11=float(sco[1]), q09=float(sco[2]))))
    allc.sort(key=lambda t: -t[0]); return allc


if __name__ == '__main__':
    out = sys.argv[1]; ref = json.load(open(os.path.join(ROOT, 'results', 'v2', 'ref_polish.json')))['best']['chi2']
    dc = float(os.environ.get('MAXDC', 3.84)); pts = []
    for f in sys.argv[2:]:
        d = json.load(open(f)); pts += [dict(r, src=os.path.basename(f)) for r in d['all'] if np.isfinite(r.get('chi2', np.inf)) and r['chi2'] <= ref + dc + 1.0]
    pts.sort(key=lambda r: r['chi2']); res = []; seen = []
    for r in pts:
        x = np.array(r['x'], float); key = np.concatenate([x[11:19], np.log10(np.abs(x[:11]) + 1e-8)])
        if any(np.abs(key - k).max() < 1e-3 for k in seen): continue
        cl = best_rg_quartics(x, r['eta']); a = None; b = None
        for b_ in cl[:12]:                                      # best score first; the vacuum test depends on the RG-only quartics too, so fall through until the complete gate passes
            a_ = AC.accept(x, b_[1], ref, logL=None, collider=True, n_vac=80)
            if a_['status'] == 'PASS': a, b = a_, b_; break
            a = a_
        st = 'no valid RG quartics' if not cl else ('PASS (score %.2f)' % b[0] if b is not None else 'FAIL %s' % (a.get('failed_cuts'),))
        print('%s chi2 %.4f -> %s' % (r.get('start', r.get('seed')), r['chi2'], st), flush=True)
        if a is not None and b is not None and a['status'] == 'PASS':
            seen.append(key); res.append(dict(name='%s_%s' % (r['src'], r.get('start', r.get('seed'))), x=list(map(float, x)), eta=list(map(float, b[1])), chi2=float(a['chi2']), Lf_start=b[0], reach_components=b[2]))
    json.dump(res, open(out, 'w'), indent=1); print(len(res), 'valid starts')
