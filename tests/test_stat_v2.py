"""Statistic V2: LFV/EDM upper limits are hard cuts and do not enter chi2_acc; cosmology is a classification; the full surrogate chi2 is the optimiser guide."""
import os, sys, json
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H
pytestmark = pytest.mark.skipif(not H.STAT_V2, reason='V2 only')
D = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_input_polished.json')))['BM1']


def test_hard_limits_exclude_classified():
    hl = H.hard_limits()
    assert 'm_ee' not in hl and hl['sum_m'] == H.GEN_SUMM and len(hl) > 3
    assert all(k not in hl for k in H.CLASSIFY if k != 'sum_m')


def test_chi2_acc_independent_of_lfv_limits():
    e = H.evaluate(list(D['x']), 'NO', eta=D['eta'])
    assert 'chi2_acc' in e and e['chi2_acc'] <= e['chi2'] + 1e-9
    parts = e['chi_osc'] + e['chi_univ'] + e['chi_stu'] + e['chi_bounds']['amu'] + 1e3 * e['pen']
    assert e['chi2_acc'] == pytest.approx(parts, abs=1e-9)


def test_classify_flags_monotone():
    c = H.classify(dict(sum_m=0.05, m_ee=0.001)); assert all(c.values())
    c = H.classify(dict(sum_m=0.10, m_ee=0.001)); assert not c['sum_m_le_0.0642'] and not c['sum_m_le_0.072'] and c['sum_m_le_0.12']


def test_two_ratio_correlation():
    assert H.UNIV_KEYS == ('tm', 'te') and H.UNIV_CORR[0, 1] == pytest.approx(0.67)


def test_conversion_envelope_brackets_incoherent_sum():
    o = H.evaluate(list(D['x']), 'NO', eta=D['eta'])['obs']
    if o.get('lfv_complete'):
        assert o['Cr_Au_lo'] == o['Cr_Au'] == o['Cr_Au_hi']
    else:
        assert o['Cr_Au_lo'] <= o['Cr_Au'] <= o['Cr_Au_hi']
    assert 'Cr_Au' in H.hard_limits() and 'Cr_Au_lo' not in H.hard_limits()
    if o.get('lfv_complete'): assert 'conversion_robust' not in H.classify(o)
