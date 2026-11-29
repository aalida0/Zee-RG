"""Summary of a campaign pilot directory: gate-stage rejection fractions, throughput, certified status of stored points, and split-R-hat between the two chains of each start.  Usage: python3 gate2/pilot_summary.py DIR OUT.json"""
import sys, os, json, glob, numpy as np
def rhat(ch):   # ch: list of 1-D arrays (equal length), split each in two
    ch = [np.asarray(c, float) for c in ch]; n = min(len(c) for c in ch) // 2 * 2; s = [c[:n//2] for c in ch] + [c[n//2:n] for c in ch]
    m = n // 2; W = np.mean([np.var(c, ddof=1) for c in s]); B = m * np.var([np.mean(c) for c in s], ddof=1); v = (m - 1) / m * W + B / m
    return float(np.sqrt(v / W)) if W > 0 else float('nan')
D = sys.argv[1]; F = sorted(glob.glob(os.path.join(D, 'camp_*.json'))); C = [json.load(open(f)) for f in F]
tot = dict(prop=sum(c['n_prop'] for c in C), acc=sum(c['n_acc'] for c in C), wall=sum(c['wall'] for c in C)); rej = {}
for c in C:
    for k, v in c['rejects'].items(): rej[k] = rej.get(k, 0) + v
print('chains', len(C), 'proposals', tot['prop'], 'accepted %.1f%%' % (100 * tot['acc'] / tot['prop']), 'throughput %.1f prop/s per chain' % (tot['prop'] / tot['wall']))
print('rejections (fraction of proposals):', {k: round(v / tot['prop'], 3) for k, v in sorted(rej.items(), key=lambda t: -t[1])})
pts = [p for c in C for p in c['points']]; st = {}
for p in pts: st[p['final_status']] = st.get(p['final_status'], 0) + 1
rc = {}
for p in pts: k = (p.get('cert') or {}).get('reach_class'); rc[k] = rc.get(k, 0) + 1
print('stored points', len(pts), 'final_status', st, 'reach_class', rc)
fn = {'log10 mu_e_g': lambda p: np.log10(p['obs']['mu_e_g']), 'log10 tau_mu_g': lambda p: np.log10(p['obs']['tau_mu_g']), 'log10 h_tau_mu': lambda p: np.log10(p['obs']['h_tau_mu']), 'ln tb': lambda p: np.log(p['masses']['tb']),
      'm1': lambda p: p['masses']['m1'], 'mH-mA': lambda p: p['masses']['mH'] - p['masses']['mA'], 'chi2': lambda p: p['chi2'], 'cert min': lambda p: (p.get('cert') or {}).get('min', np.nan)}
by = {}
for c in C: by.setdefault(c['start'], []).append(c)
R = {}
for s, cs in sorted(by.items()):
    if len(cs) < 2: continue
    for name, f in fn.items():
        try: R.setdefault(name, {})[s] = rhat([[f(p) for p in c['points']] for c in cs])
        except Exception: pass
print('split-R-hat per start (2 chains of %d stored points):' % min(len(c['points']) for c in C))
for name, d in R.items(): print('  %-16s' % name, {s: round(v, 2) for s, v in d.items()})
rng = {}
for name, f in fn.items():
    v = np.array([f(p) for p in pts], float); v = v[np.isfinite(v)]
    if len(v): rng[name] = [float(v.min()), float(np.median(v)), float(v.max())]
print('range (min, median, max) of stored points:', {k: [round(x, 3) for x in v] for k, v in rng.items()})
json.dump(dict(totals=tot, rejections=rej, status=st, reach_class=rc, rhat=R, ranges=rng), open(sys.argv[2], 'w'), indent=1)
