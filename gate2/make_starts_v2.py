"""V2 pilot starts: the polished reference points and the witness that pass the COMPLETE gate (accept.accept with HiggsTools, vacuum search, nominal cutoff not required).
Usage: python3 -W ignore gate2/make_starts_v2.py OUT.json"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import accept as AC
ref = json.load(open(os.path.join(ROOT, 'results', 'v2', 'ref_polish.json'))); cmin = ref['best']['chi2']
w = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json')))
cands = [('witness', w['x'], w['eta'])] + [('ref_%s_s%s' % (r.get('start'), r.get('seed')), r['x'], r['eta']) for r in ref['all']]
out = []
for name, x, eta in cands:
    r = AC.accept(np.array(x, float), np.array(eta, float), cmin, logL=None, collider=True, n_vac=80)
    print(name, r['status'], 'chi2 %.4f' % r.get('chi2', float('nan')), r.get('failed_cuts'), flush=True)
    if r['status'] == 'PASS': out.append(dict(name=name, x=list(map(float, x)), eta=list(map(float, eta)), chi2=r['chi2']))
json.dump(out, open(sys.argv[1], 'w'), indent=1); print(len(out), 'valid starts')
