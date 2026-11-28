"""Release freeze (V14): the production configuration is ZEE_INPUTS=modern2026 with the general charged-charged T term (legacy T OFF).  Run in subprocesses with a clean environment so
that the archive-reproduction mode of tests/legacy_archive/conftest.py (ZEE_STU_LEGACY_HG=1) cannot leak into the check; the test FAILS if the production code path uses the legacy term."""
import os, sys, json, subprocess, re, glob
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AMBIENT = ('ZEE_STU', 'ZEE_Z95', 'ZEE_SUMM_LIMIT', 'ZEE_STU_LEGACY_HG', 'ZEE_ING', 'ZEE_INPUTS', 'ZEE_NO_CONV')


def prov(extra=None):
    e = {k: v for k, v in os.environ.items() if k not in AMBIENT}; e.update(extra or {})
    code = 'import sys, json; sys.path.insert(0, %r); from zee import hgmodel as H; print(json.dumps(H.provenance()))' % ROOT
    return json.loads(subprocess.run([sys.executable, '-W', 'ignore', '-c', code], capture_output=True, text=True, env=e, cwd=ROOT, check=True).stdout.strip().split('\n')[-1])


def test_modern2026_is_legacy_free():
    p = prov({'ZEE_INPUTS': 'modern2026'})
    assert p['legacy_T'] is False and p['zee_inputs'] == 'modern2026' and p['stu_source'] == 'rpp2026'
    assert abs(p['z95'] - 1.95996) < 1e-9 and abs(p['sum_m_limit_eV'] - 0.0642) < 1e-12
    assert p['stu_central'] == [0.018, 0.04, -0.013]


def test_legacy_mode_is_explicit_and_reported():
    assert prov({'ZEE_INPUTS': 'modern2026', 'ZEE_STU_LEGACY_HG': '1'})['legacy_T'] is True


def test_release_entry_points_default_to_modern2026_and_never_enable_legacy():
    entry = ['gate2/benchmarks.py', 'gate2/reeval_archive.py', 'gate2/validate_finalist.py', 'gate2/refit_hw.py', 'gate2/polish_point.py', 'gate2/dipole_interference.py', 'validation/two_loop_matched.py']
    for f in entry:
        s = open(os.path.join(ROOT, f)).read()
        assert "setdefault('ZEE_INPUTS', 'modern2026')" in s, f
        assert not re.search(r"environ\[['\"]ZEE_STU_LEGACY_HG['\"]\]\s*=|setdefault\(['\"]ZEE_STU_LEGACY_HG", s), f


def test_only_the_archive_conftest_sets_legacy():
    hits = [f for f in glob.glob(os.path.join(ROOT, '**', '*.py'), recursive=True) if re.search(r"(environ\[['\"]ZEE_STU_LEGACY_HG['\"]\]\s*=|setdefault\(['\"]ZEE_STU_LEGACY_HG)", open(f).read()) and 'test_release_freeze' not in f]
    assert [os.path.relpath(h, ROOT) for h in hits] == ['tests/legacy_archive/conftest.py']


def test_release_records_state_modern2026():
    for f in ('results/corrected/validation/validate_BM1.json', 'results/corrected/validation/validate_BP3c.json'):
        p = os.path.join(ROOT, f)
        if os.path.exists(p): assert json.load(open(p))['meta']['zee_inputs'] == 'modern2026', f
    r = json.load(open(os.path.join(ROOT, 'results', 'prod1', 'reeval_corrected_all_v14.json')))
    assert r['env']['ZEE_INPUTS'] == 'modern2026' and 'ZEE_STU_LEGACY_HG' not in r['env']


def test_this_pytest_process_runs_the_release_configuration():
    """the ordinary test process itself must be legacy-free: production code in this process uses modern2026 and the general charged-charged T term"""
    sys.path.insert(0, ROOT)
    from zee import hgmodel as H
    p = H.provenance()
    assert p['legacy_T'] is False and p['zee_inputs'] == 'modern2026', p
