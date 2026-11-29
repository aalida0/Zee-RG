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


def test_two_loop_matched_records_are_complete_and_traceable():
    for k in ('BM1', 'BP3c'):
        d = R('corrected', 'two_loop_matched_%s.json' % k); m = d['__meta__']
        assert all(m.get(f) for f in ('source_record_sha256', 'pyrate_rges_sha256', 'record_zee_inputs')) and m['record_zee_inputs'] == 'modern2026'
        modes = [x for x in d if x != '__meta__']; assert len(modes) == 7
        for x in modes:
            r = d[x]; assert r['complete'] and r['n_defined'] == r['n_variants'] == 13 and r['n_ineligible'] == 0
            assert abs(r['min_1loop'] - r['min_production']) < 1e-3 and 0.4 < r['min_2loop'] - r['min_1loop'] < 0.8


def test_boundary_and_spectrum_sensitivities_belong_to_the_final_vectors():
    t = R('corrected', 'threshold_nbhd.json'); b = R('corrected', 'benchmarks_corrected.json')
    for k in PTS:
        assert abs(t[k]['base'][0] - b[k]['robustness']['default']['log10Lambda']) < 1e-3
        x = R('corrected', 'benchmarks_input_final.json')[k]['x']; assert [round(v, 9) for v in x] == [round(v, 9) for v in b[k]['x']]
        assert all(p in b[k]['robustness'] for p in ('spec_x0.98', 'spec_x0.99', 'spec_x1.01', 'spec_x1.02'))


def test_vvphi_effect_is_small():
    d = R('corrected', 'stu_vvphi_effect.json')
    for k in PTS: assert abs(d[k]['delta_chi2_total']) < 0.01


def test_bp3_hb_rate_sensitivity_record():
    d = R('corrected', 'bp3_hb_sensitivity.json'); n = d['nominal']
    assert abs(n['limits']['H'][0] - 0.93277) < 1e-4 and n['limits']['H'][2] == 1911102671 and n['allowed']
    assert 1.07 < d['headroom_common_factor'] < 1.075
    sc = {round(r['factor'], 3): r for r in d['common_ggF_factor_scan']}; assert sc[1.1]['allowed'] is False and sc[1.05]['allowed'] is True
    assert abs(d['only_H_ggF']['HB'] + d['only_A_ggF']['HB'] - n['limits']['H'][0]) < 0.01      # the H and A rates are added


def test_dataset_pins_verify_when_the_datasets_are_present():
    import pytest
    if not (os.path.isdir('/tmp/hbdataset') and os.path.isdir('/tmp/hsdataset')): pytest.skip('datasets not checked out')
    r = subprocess.run([sys.executable, '-I', os.path.join(ROOT, 'scripts', 'verify_pins.py'), '/tmp'], capture_output=True, text=True); assert r.returncode == 0, r.stdout + r.stderr


def test_bp3b_variant_is_matching_complete_and_passes_the_gate():
    import validate_finalist as VF2
    v = R('corrected', 'validation', 'validate_BP3b.json'); a = VF2.assess(v); b = R('corrected', 'benchmarks_BP3b.json')['BP3b']
    assert a['classification'].startswith('robust') and a['n_prescriptions_complete'] == 7 and a['robust_scale'] > 11.2
    assert b['accepted'] and b['status'] == 'PASS' and abs(b['chi2'] - 14.06715) < 1e-4 and b['observables']['mu_e_g'] > 6e-14
    base = R('corrected', 'benchmarks_corrected.json')['BP3c']['x']; assert abs(b['x'][16] - base[16] - 0.05) < 1e-12 and all(abs(p - q) < 1e-12 for i, (p, q) in enumerate(zip(b['x'], base)) if i != 16)
