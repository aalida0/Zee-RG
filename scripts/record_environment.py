"""Record the runtime environment and sha256 checksums of the release records (V15).  Usage: python3 -I scripts/record_environment.py [OUT=results/release_environment.json]
Writes python/package versions, platform, git commit, frozen configuration and the sha256 of every record cited by the paper."""
import sys, os, json, hashlib, platform, subprocess, importlib
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, 'results', 'release_environment.json')
sha = lambda f: hashlib.sha256(open(f, 'rb').read()).hexdigest()
def ver(m):
    from importlib import metadata
    for n in (m, {'Higgs': 'HiggsTools'}.get(m, m)):
        try: return metadata.version(n)
        except Exception: pass
    try: return getattr(importlib.import_module(m), '__version__', 'unknown')
    except Exception as e: return 'unavailable: %s' % type(e).__name__
def git(*a):
    try: return subprocess.run(['git', '-C', ROOT] + list(a), capture_output=True, text=True).stdout.strip() or None
    except Exception: return None
REC = ['results/refit_reference_corrected.json', 'results/release_pins.json', 'results/corrected/benchmarks_corrected.json', 'results/corrected/benchmarks_input_final.json', 'results/corrected/threshold_nbhd.json',
       'results/corrected/dipole_interference.json', 'results/corrected/conversion_removal.json', 'results/corrected/stu_vvphi_effect.json', 'results/corrected/two_loop_matched_BM1.json', 'results/corrected/two_loop_matched_BP3c.json',
       'results/corrected/input_sensitivity.json'] + ['results/corrected/validation/validate_%s.json' % n for n in ('BM1', 'BP1', 'BM2', 'BP3c')] + ['results/corrected/inputs/%s.json' % n for n in ('BM1', 'BP1', 'BM2', 'BP3c')]
rec = {f: sha(os.path.join(ROOT, f)) for f in REC if os.path.exists(os.path.join(ROOT, f))}
res = dict(python=sys.version, platform=platform.platform(), packages={m: ver(m) for m in ('numpy', 'scipy', 'mpmath', 'sympy', 'pytest', 'Higgs', 'matplotlib')},
           git_commit=git('rev-parse', 'HEAD'), data_pins=json.load(open(os.path.join(ROOT, 'results', 'release_pins.json'))), git_dirty=bool(git('status', '--porcelain')), zee_inputs=os.environ.get('ZEE_INPUTS', 'modern2026'), missing=[f for f in REC if f not in rec], sha256=rec)
json.dump(res, open(out, 'w'), indent=1); print('wrote', out, len(rec), 'checksums')
