"""V14 records (ZEE_INPUTS=modern2026, corrected T and S+U): the four benchmarks pass the corrected gate against the polish-only reference minimum, the archive re-evaluation is consistent with it,
and the tables of the paper are regenerated from the stored validation records."""
import json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = lambda *p: json.load(open(os.path.join(ROOT, 'results', *p)))
PTS = ('BM1', 'BM2', 'BP1', 'BP3c')


def test_benchmarks_inside_corrected_limit():
    B = R('corrected', 'benchmarks_corrected.json'); c = R('refit_reference_corrected.json')['best']['chi2']
    for k in PTS: assert B[k]['accepted'] and abs(B[k]['chi2_min'] - c) < 1e-9 and B[k]['chi2'] <= c + 3.84


def test_archive_reeval_consistent():
    r = R('prod1', 'reeval_corrected_all_v14.json'); c = R('refit_reference_corrected.json')['best']['chi2']
    assert abs(r['cmin'] - c) < 1e-9 and r['n'] == len(r['records']) == 559
    assert all(x['chi2_new'] <= c + 3.84 for x in r['records'] if x['status_new'] == 'PASS')
    assert sum(x['status_new'] == 'PASS' for x in r['records']) == 209 and sum(x['status_new'] == 'PASS' for x in r['records'] if x.get('also_finalist')) == 10


def test_input_sensitivity_primary_margins():
    I = R('corrected', 'input_sensitivity.json'); m = I['primary']['margin']
    assert all(m[p] > 0 for p in PTS) and I['oblique2016']['margin']['BM1'] < 0 and all(I['oblique2016']['margin'][p] > 0 for p in ('BM2', 'BP1', 'BP3c'))


def test_validation_records_state_modern2026_and_classification():
    sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
    import validate_finalist as VF
    cls = {}
    for k in PTS:
        v = R('corrected', 'validation', 'validate_%s.json' % k); assert v['meta']['zee_inputs'] == 'modern2026'
        cls[k] = VF.assess(v)['classification']
    assert cls['BM1'].startswith('robust') and cls['BP3c'].startswith('robust') and cls['BP1'].startswith('EP-clean') and cls['BM2'].startswith('EP-clean')


def test_table_generator_runs_on_the_records():
    out = subprocess.run([sys.executable, '-W', 'ignore', os.path.join(ROOT, 'gate2', 'make_table_prod1.py')], capture_output=True, text=True, check=True).stdout
    assert out.startswith('% columns: BM1 BM2 BP1 BP3c') and 'n/a' not in out and 'complete prescriptions' in out and 'NOT\\_TESTED' in out


def test_interference_record_reconstructs_the_production_rate():
    d = R('corrected', 'dipole_interference.json')
    for k in PTS: assert d[k]['recon_AR_rel_err'] < 1e-9 and abs(d[k]['br_from_total'] / d[k]['br_production'] - 1) < 1e-9 and 0 < d[k]['C_internal_HA'] < 0.05
