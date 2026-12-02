"""Frozen analysis environment, identical to gate2/prescan_smoke.py. Import this BEFORE zee/hgmodel in every fast_scan entry point."""
import os
ENV = {'ZEE_INPUTS': 'modern2026', 'ZEE_STAT_V2': '1', 'ZEE_STU': 'rpp2026', 'ZEE_Z95': '1.95996', 'ZEE_SUMM_LIMIT': '0.0642', 'ZEE_FLAVOUR_CUTS': '1', 'ZEE_LFV_FULL': '1', 'ZEE_MH': '125.13'}
for _k, _v in ENV.items():
    if os.environ.get(_k, _v) != _v: raise RuntimeError('conflicting input override: ' + _k)
    os.environ[_k] = _v
for _k in ('ZEE_NO_CONV', 'ZEE_STU_LEGACY_HG', 'ZEE_ARCHIVE_TESTS', 'ZEE_HB_RATIO_MAX', 'ZEE_HBDATA', 'ZEE_HSDATA'):
    if os.environ.get(_k) not in (None, '', '0'): raise RuntimeError('unexpected override ' + _k)
