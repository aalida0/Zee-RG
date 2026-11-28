"""Effect of the gauge-boson/Goldstone terms proportional to c_{beta-alpha}^2 (vvphi) in S, T, S+U on the oblique chi2 and on the total chi2 of the four benchmarks (V15): toggles zee.stu.stu(..., vvphi) in the production objective.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/stu_vvphi_effect.py > results/corrected/stu_vvphi_effect.json"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
from zee import hgmodel as H, stu as S
d = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_final.json'))); out = {}
dflt = S.stu.__defaults__; assert dflt[-1] is True, dflt
for n, v in d.items():
    r = {}
    for flag in (True, False):
        S.stu.__defaults__ = dflt[:-1] + (flag,); e = H.evaluate(list(v['x']), 'NO', eta=v['eta']); r['vvphi_%s' % flag] = dict(chi2=float(e['chi2']), chi_stu=float(e['chi_stu']), stu=list(map(float, e['stu'])), cba=float(H.scalar_sector(v['x'])['cba']))
    S.stu.__defaults__ = dflt
    a, b = r['vvphi_True'], r['vvphi_False']; r['delta_chi2_total'] = a['chi2'] - b['chi2']; r['delta_chi_stu'] = a['chi_stu'] - b['chi_stu']; r['delta_stu'] = [p - q for p, q in zip(a['stu'], b['stu'])]; out[n] = r
    print(n, 'c_ba=%.4f  d(chi2)=%+.2e  d(chi_stu)=%+.2e  d(S,T,U)=%s' % (a['cba'], r['delta_chi2_total'], r['delta_chi_stu'], ['%.1e' % q for q in r['delta_stu']]), file=sys.stderr)
print(json.dumps(out, indent=1))
