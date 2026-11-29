"""Pre-scan configuration: conversion switched off changes the statistic negligibly; the heavy-neutral HiggsBounds ratio is recorded for the benchmarks (skips without HiggsTools)."""
import os, sys, json, subprocess, pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json')))
CODE = "import sys,json,numpy as np; sys.path[:0]=[%r,%r]; from zee import hgmodel as H; B=json.load(open(%r)); print(json.dumps([H.evaluate(list(B[n]['x']),'NO',eta=np.array(B[n]['eta']))['chi2'] for n in ('BM1','BM2','BP1','BP3c')]))"
def chi2(extra):
    env = dict(os.environ, ZEE_INPUTS='modern2026', **extra); env.pop('ZEE_NO_CONV', None) if 'ZEE_NO_CONV' not in extra else None
    out = subprocess.run([sys.executable, '-W', 'ignore', '-c', CODE % (ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json'))], capture_output=True, text=True, env=env, check=True).stdout
    return json.loads(out.strip().splitlines()[-1])
def test_conversion_off_changes_chi2_negligibly():
    a = chi2({}); b = chi2({'ZEE_NO_CONV': '1'})
    assert max(abs(x - y) for x, y in zip(a, b)) < 1e-5
def test_hb_ratio_recorded():
    pytest.importorskip('Higgs.predictions'); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]; os.environ.setdefault('ZEE_INPUTS', 'modern2026')
    import numpy as np, hcoll
    col, _ = hcoll.run(list(B['BP3c']['x']), np.array(B['BP3c']['eta'])); assert abs(col['HB_max_obsRatio_HA'] - 0.933) < 0.005
