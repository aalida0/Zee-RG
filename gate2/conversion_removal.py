"""Conversion-term diagnostic (V14): remove the incomplete mu->e conversion estimate (ZEE_NO_CONV=1: Cr_Au bound -> 1e9) from the statistic and the cuts, repeat the polish refit
and re-evaluate the four benchmarks.  Shows that the estimate neither moves the reference minimum nor changes eligibility; it is not a conversion prediction.
Usage: python3 -W ignore gate2/conversion_removal.py -> results/corrected/conversion_removal.json"""
import os, sys, json, subprocess
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CODE = r'''
import sys, os, json
sys.path[:0] = [%r, os.path.join(%r, 'gate1'), os.path.join(%r, 'gate2')]
from zee import hgmodel as H
B = json.load(open(os.path.join(%r, 'results', 'corrected', 'benchmarks_corrected.json'))); out = {}
for k, r in B.items():
    e = H.evaluate(list(r['x']), 'NO', eta=r['eta']); out[k] = dict(chi2=float(e['chi2']), Cr_Au=float(e['obs']['Cr_Au']), Cr_Au_limit=float(H.BOUNDS['Cr_Au'][0]), chi2_Cr=float(e['chi_bounds'].get('Cr_Au', 0.0)))
print(json.dumps(out))
''' % (ROOT, ROOT, ROOT, ROOT)
res = {}
for tag, env in (('with', {}), ('removed', {'ZEE_NO_CONV': '1'})):
    e = dict(os.environ, ZEE_INPUTS='modern2026', **env); e.pop('ZEE_STU_LEGACY_HG', None)
    res[tag] = json.loads(subprocess.run([sys.executable, '-W', 'ignore', '-c', CODE], capture_output=True, text=True, env=e, cwd=ROOT).stdout.strip().split('\n')[-1])
    r = subprocess.run([sys.executable, '-W', 'ignore', 'gate2/refit_multistart.py', 'P', '5'], capture_output=True, text=True, env=dict(e, NFEV='4000', ETA_BOX='3.0', ORD='NO'), cwd=ROOT)
    res[tag]['_refit_min'] = json.load(open(os.path.join(ROOT, 'results', 'refit_ms_P.json')))['best']['chi2']
json.dump(res, open(os.path.join(ROOT, 'results', 'corrected', 'conversion_removal.json'), 'w'), indent=1); print(json.dumps(res, indent=1))
