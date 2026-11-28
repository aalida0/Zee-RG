"""Two-loop beta functions (PyR@TE 3) applied to the MATCHED boundary quartics of the validated benchmarks (V14 P1).
For each matching prescription and each of the 13 variants the stored matched boundary (matched_c, mu_0, g_0 of results/*/validate_<name>.json) is evolved with (a) the generated one-loop
and (b) the generated one- plus two-loop beta functions (validation/pyrate_RGEs_2loop_full.py), with the failure criteria of gate2/cert.py, and compared with the production one-loop first-failure scale
stored in the same record.  This tests the robustness of the one-loop RG step only: the boundary values are the one-loop matched ones (no two-loop threshold corrections), top and rho Yukawas only, real quartics.
Usage: ZEE_INPUTS=modern2026 python3 -W ignore validation/two_loop_matched.py NAME RECORD.json [--modes ep,full-max,...] > out.json"""
import sys, os, json, numpy as np
os.environ.setdefault('ZEE_INPUTS', 'modern2026')   # release default (V14 freeze): RPP-2026 oblique fit, z=1.95996, DESI-DR2; legacy T is OFF unless ZEE_STU_LEGACY_HG=1
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2'), os.path.join(ROOT, 'validation')]
import two_loop_check as TL, bench, cert as CE, validate_finalist as VF
if __name__ == '__main__':
    name, recf = sys.argv[1], sys.argv[2]; modes = sys.argv[sys.argv.index('--modes') + 1].split(',') if '--modes' in sys.argv else None
    rec = json.load(open(recf)); mod = TL.load_rges(os.path.join(ROOT, 'validation', 'pyrate_RGEs_2loop_full.py'))
    x = np.array(rec['meta']['x'], float); eta = np.array(rec['meta']['eta'], float); sc, c0 = bench.coup(x, eta); r = -sc['tb']; out = {}
    for mode, mv in rec['matching'].items():
        if modes and mode not in modes: continue
        res = {}
        for p, v in mv['variants'].items():
            if v.get('matched_c') is None: res[p] = dict(skipped=v.get('fail')); continue
            scale = float(p.split('_')[1]) if p.startswith('qscale') else 1.0; c = np.array(v['matched_c'], float) * scale; mu0 = v['mu0']; g0 = v['g0']
            l1 = TL.run(mod, 1, c, np.log(mu0), r, g0); l2 = TL.run(mod, 2, c, np.log(mu0), r, g0)
            res[p] = dict(production=v['log10Lambda'], pyrate_1loop=l1[0], pyrate_2loop=l2[0], fail_1=str(l1[1]), fail_2=str(l2[1]))
        ok = [v for v in res.values() if 'pyrate_2loop' in v]
        elig = lambda v: CE.eligible(CE.variant_status(str(v['fail_1']))) and CE.eligible(CE.variant_status(str(v['fail_2']))) and v['production'] is not None    # physical stop in BOTH loop orders (no numerical stop, no undefined variant)
        complete = len(res) == len(rec['meta']['variants']) and len(ok) == len(res) and all(elig(v) for v in ok)
        mn = lambda f: (min(f(v) for v in ok) if complete else None)     # a displayed minimum is a 13/13 minimum or None
        out[mode] = dict(complete=complete, n_variants=len(res), n_defined=len(ok), n_ineligible=sum(not elig(v) for v in ok), variants=res, min_production=mn(lambda v: v['production']), min_1loop=mn(lambda v: v['pyrate_1loop']), min_2loop=mn(lambda v: v['pyrate_2loop']),
                         max_abs_1loop_vs_production=(max(abs(v['pyrate_1loop'] - v['production']) for v in ok) if complete else None))
        print(name, mode, 'complete' if out[mode]['complete'] else 'INCOMPLETE', 'prod %s | pyrate 1-loop %s | 2-loop %s' % tuple('%.2f' % out[mode][k] if out[mode][k] is not None else 'None' for k in ('min_production', 'min_1loop', 'min_2loop')), file=sys.stderr, flush=True)
    import hashlib
    out['__meta__'] = dict(source_record=os.path.relpath(recf, ROOT), source_record_sha256=hashlib.sha256(open(recf, 'rb').read()).hexdigest(), x=rec['meta']['x'], eta=rec['meta']['eta'], record_code_hash=rec['meta'].get('code_hash'),
                           record_git_commit=rec['meta'].get('git_commit'), record_zee_inputs=rec['meta'].get('zee_inputs'), pyrate_rges_sha256=hashlib.sha256(open(os.path.join(ROOT, 'validation', 'pyrate_RGEs_2loop_full.py'), 'rb').read()).hexdigest())
    print(json.dumps(out, indent=1, default=float))
