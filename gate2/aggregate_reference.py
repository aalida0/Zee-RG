"""Deterministic aggregation of the reference minimum (V15).  Scans refit_ms_*.json (and optionally the local-refit file) in SRC_DIR, RE-EVALUATES the stored best vector of every file under the ACTIVE inputs
(ZEE_INPUTS...), and writes the lowest to OUT with: chi2, x, eta, source file, sha256 of every source, the run provenance (inputs, T term, code state) and per-batch re-evaluated minima.
It never overwrites the frozen paper reference results/refit_reference_corrected.json unless --overwrite-frozen is given; a fresh run is written to OUT (default results/refit_reference_fresh.json) and the
difference to the frozen reference is recorded.  Usage: ZEE_INPUTS=modern2026 python3 gate2/aggregate_reference.py [SRC_DIR] [OUT] [--overwrite-frozen]"""
import sys, os, json, glob, hashlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from zee import hgmodel as H
FROZEN = os.path.join(ROOT, 'results', 'refit_reference_corrected.json')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
if __name__ == '__main__':
    a = [x for x in sys.argv[1:] if not x.startswith('--')]; src = a[0] if a else os.path.join(ROOT, 'results'); out = a[1] if len(a) > 1 else os.path.join(ROOT, 'results', 'refit_reference_fresh.json')
    ordr = os.environ.get('ORD', 'NO'); cand = []; srcs = {}
    for f in sorted(glob.glob(os.path.join(src, 'refit_ms_*.json'))):
        d = json.load(open(f)); srcs[os.path.basename(f)] = sha(f)
        for r in d['all'][:3]:     # the three best of each batch, re-evaluated under the active inputs
            c = float(H.evaluate(list(r['x']), ordr, eta=list(r['eta']))['chi2'])
            if c == c and c != float('inf'): cand.append(dict(chi2=c, stored_chi2=r['chi2'], x=r['x'], eta=r['eta'], src=os.path.basename(f), seed=r.get('seed')))
    assert cand, 'no candidates in %s' % src
    cand.sort(key=lambda r: r['chi2']); best = cand[0]
    batch = {}
    for r in cand: batch.setdefault(r['src'], r['chi2'])
    res = dict(best=dict(chi2=best['chi2'], x=best['x'], eta=best['eta']), source=best['src'], batch_best=batch, top=cand[:5], n_candidates=len(cand), source_sha256=srcs, ordering=ordr, provenance=H.provenance(),
               reevaluated_under_active_inputs=True, frozen_reference=(json.load(open(FROZEN))['best']['chi2'] if os.path.exists(FROZEN) else None))
    res['delta_to_frozen'] = None if res['frozen_reference'] is None else best['chi2'] - res['frozen_reference']
    if os.path.abspath(out) == os.path.abspath(FROZEN) and '--overwrite-frozen' not in sys.argv: sys.exit('refusing to overwrite the frozen reference %s (use --overwrite-frozen)' % FROZEN)
    json.dump(res, open(out, 'w'), indent=1); print('best %.9f (%s) frozen %s -> %s' % (best['chi2'], best['src'], res['frozen_reference'], out))
