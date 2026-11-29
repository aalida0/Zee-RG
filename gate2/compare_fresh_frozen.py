"""Compare a fresh reproduction (V16) with the frozen paper records: reference minimum, chi2 margins and acceptance of the four benchmarks, rates, scales.
Usage: python3 -I gate2/compare_fresh_frozen.py RUN_DIR      (RUN_DIR holds refit_reference_fresh.json and benchmarks.json)
Prints a table and writes RUN_DIR/comparison.json; exit status 1 if the acceptance of a benchmark differs or a number deviates beyond the stated tolerances."""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = sys.argv[1]
fr = json.load(open(os.path.join(ROOT, 'results', 'refit_reference_corrected.json')))['best']['chi2']; fz = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json')))
ref = json.load(open(os.path.join(R, 'refit_reference_fresh.json')))['best']['chi2']; nw = json.load(open(os.path.join(R, 'benchmarks.json')))
rows = {}; bad = []
print('reference minimum: frozen %.9f fresh %.9f difference %+.3g' % (fr, ref, ref - fr))
for k, a in fz.items():
    if k not in nw: bad.append('%s missing in fresh run' % k); continue
    b = nw[k]; ch = lambda r: r.get('chi2') if 'chi2' in r else r['gate']['chi2']
    d = dict(chi2_frozen=ch(a), chi2_fresh=ch(b), margin_frozen=fr + 3.84 - ch(a), margin_fresh=ref + 3.84 - ch(b), accepted_frozen=a.get('accepted'), accepted_fresh=b.get('accepted'), status_frozen=a.get('status'), status_fresh=b.get('status'),
             log10Lambda_frozen=a['robustness']['default']['log10Lambda'], log10Lambda_fresh=b['robustness']['default']['log10Lambda'])
    rows[k] = d; print('%-5s chi2 %.5f/%.5f margin %+.3f/%+.3f accepted %s/%s status %s/%s log10L %.3f/%.3f' % (k, d['chi2_frozen'], d['chi2_fresh'], d['margin_frozen'], d['margin_fresh'], d['accepted_frozen'], d['accepted_fresh'], d['status_frozen'], d['status_fresh'], d['log10Lambda_frozen'], d['log10Lambda_fresh']))
    if d['accepted_frozen'] != d['accepted_fresh']: bad.append('%s: acceptance changed' % k)
    if abs(d['chi2_frozen'] - d['chi2_fresh']) > 1e-5: bad.append('%s: chi2 differs by %.3g' % (k, d['chi2_fresh'] - d['chi2_frozen']))
    if abs(d['log10Lambda_frozen'] - d['log10Lambda_fresh']) > 1e-3: bad.append('%s: log10 Lambda differs' % k)
if abs(ref - fr) > 0.05: bad.append('reference minimum differs by %.3g (> 0.05): eligibility of the benchmarks must be re-examined' % (ref - fr))
json.dump(dict(reference_frozen=fr, reference_fresh=ref, benchmarks=rows, discrepancies=bad), open(os.path.join(R, 'comparison.json'), 'w'), indent=1)
print('DISCREPANCIES:', bad if bad else 'none'); sys.exit(1 if bad else 0)
