"""Sensitivity of the dominant HiggsBounds limit at a benchmark (V16): at BP3 (default) the CMS gg -> H -> mu tau search (arXiv:1911.10267) with H and A combined.
Records the effective-coupling production cross sections (HiggsTools, 13 TeV), BR(mu tau), the observed/expected ratio and its dependence on a common multiplicative change of the gg -> H, A cross sections
(a stand-in for the uncertainty of the effective-coupling production rate; NOT an independent cross-section calculation and not an acceptance study), with the factor that reaches the exclusion.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore gate2/bp3_hb_sensitivity.py [NAME=BP3c] > results/corrected/bp3_hb_sensitivity.json"""
import sys, os, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import Higgs.predictions as HP
import hcoll
cap = {}; _orig = hcoll._b
def _grab(p): cap['p'] = p; return _orig(p)
hcoll._b = _grab
name = sys.argv[1] if len(sys.argv) > 1 else 'BP3c'; rec = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json')))[name]
out, e = hcoll.run(rec['x'], rec['eta']); p = cap['p']; C = HP.Collider.LHC13; g = HP.Production.ggH
res = dict(name=name, masses=dict(H=p.particle('H').mass(), A=p.particle('A').mass()), nominal=dict(
    sigma_ggH_pb=p.particle('H').cxn(C, g), sigma_ggA_pb=p.particle('A').cxn(C, g), BR_H_mutau=p.particle('H').br(HP.Decay.mutau), BR_A_mutau=p.particle('A').br(HP.Decay.mutau),
    BR_H_tt=p.particle('H').br(HP.Decay.tt), BR_A_tt=p.particle('A').br(HP.Decay.tt)))
def ratios():
    r = _orig(p); return {k: (float(v.obsRatio()), float(v.expRatio()), int(v.limit().id())) for k, v in r.selectedLimits.items() if k in ('H', 'A')}, bool(r.allowed)
res['nominal']['limits'], res['nominal']['allowed'] = ratios()
s0 = {k: p.particle(k).cxn(C, g) for k in ('H', 'A')}; scan = []
for f in (0.8, 0.9, 0.95, 1.0, 1.05, 1.0 / res['nominal']['limits']['H'][0] * 0.999, 1.0 / res['nominal']['limits']['H'][0] * 1.001, 1.1, 1.2, 1.3):
    for k in ('H', 'A'): p.particle(k).setCxn(C, g, s0[k] * f)
    lim, ok = ratios(); scan.append(dict(factor=f, HB_H=lim['H'][0], HB_A=lim['A'][0], allowed=ok))
for k in ('H', 'A'): p.particle(k).setCxn(C, g, s0[k])
res['common_ggF_factor_scan'] = scan
# which neutral state carries the rate: switch the other off
for only in ('H', 'A'):
    other = 'A' if only == 'H' else 'H'; p.particle(other).setCxn(C, g, 0.0); lim, ok = ratios(); res['only_%s_ggF' % only] = dict(HB=lim[only][0], allowed=ok); p.particle(other).setCxn(C, g, s0[other])
res['headroom_common_factor'] = 1.0 / res['nominal']['limits']['H'][0]
print(json.dumps(res, indent=1))
