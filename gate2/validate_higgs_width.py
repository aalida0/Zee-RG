"""Audit existing Set A records and make a few targeted evaluations; never scans.

ZEE_INPUTS=modern2026 ZEE_NUFIT_DIR=... python gate2/validate_higgs_width.py \
  --records /path/to/v7fix_NO_19/validation --output results/validation_higgs_lfv/higgs_width.json
Omit --records to use the six provenance-stamped regression fixtures.
"""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'gate2')]
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
import numpy as np
from zee import hgmodel as H, observables as O, cubic as C, dipfull as D
from pilot_v7 import dump


def symbolic_check():
    import sympy as sp
    p = sp.symbols('p0:10', real=True)
    y = sum(t*t for t in p[4:8])/2
    s = sum(t*t for t in p[8:10])/2
    vacuum = {t: 0 for t in p}; vacuum[p[0]] = sp.Symbol('v', real=True)
    out = {}
    for key, op in [('lambda2', y*y/2), ('lambda9', s*y), ('lambda_h', s*s)]:
        n = 0
        for order in (2, 3):
            for idx in itertools.combinations_with_replacement(range(10), order):
                assert sp.diff(op, *(p[i] for i in idx)).subs(vacuum) == 0
                n += 1
        out[key] = dict(all_derivatives_zero=True, independent_components=n)
    return out


def predictions(x, eta):
    import hcoll
    p, out, e = hcoll.build_predictions(x, eta, ordering='NO')
    HP = hcoll.HP; data = {}
    ids = list(p.particleIds())
    for name in ids:
        h = p.particle(name); w = h.totalWidth()
        data[name] = dict(mass=h.mass(), total_width=w,
            partial_widths={k: h.br(v)*w for k,v in HP.Decay.__members__.items() if HP.validDecayFor(v, h.charge())},
            couplings={k: h.coupling(v) for k,v in HP.Coupling.__members__.items()},
            cross_sections={c+':'+k: h.cxn(coll, prod) for c,coll in HP.Collider.__members__.items()
                            for k,prod in HP.Production.__members__.items()
                            if HP.validProductionFor(prod, h.charge())},
            scalar_pair_brs={a+':'+b: h.br(a,b) for i,a in enumerate(ids) for b in ids[i:]},
            chain_brs={k+':'+a: h.br(k,a) for k in HP.ChainDecay.__members__ for a in ids})
    return data, out, e


def max_delta(a, b):
    if isinstance(a, dict): return max((max_delta(a[k], b[k]) for k in a), default=0.)
    if a is None or b is None:
        if a is not b: raise ValueError('prediction availability changed')
        return 0.
    return float(np.max(np.abs(np.asarray(a)-np.asarray(b))))


def audit(records=None):
    fixture = json.loads((ROOT/'tests/fixtures/fixed_spectrum/records.json').read_text())
    B = json.loads((ROOT/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']
    rows = []
    if records:
        for p in sorted(Path(records).glob('cand_*.json')):
            r = json.loads(p.read_text()); c = r['candidate']
            if c['set'] == 'A': rows.append(dict(source=p.name, sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                candidate=c, baseline_status=r['baseline_status'], sc=r['baseline'].get('sc'),
                obs=r['baseline'].get('obs'), collider=r['baseline'].get('collider')))
        if not rows: raise ValueError('No Set A validation records found')
    else: rows = fixture['BP2'] + fixture['BP5']
    result = dict(provenance=fixture['_provenance'], symbolic=symbolic_check(), benchmarks={})
    for bp in ('BP2', 'BP5'):
        bm = next(v for k,v in B.items() if k.startswith(bp+'_'))
        x, eta = np.array(bm['x']), np.array(bm['eta']); sc = H.scalar_sector(x)
        c0 = C.quartics(sc, eta); K0,T0 = C.tensors(c0, sc); st0,_ = C.states(c0, sc)
        pred0, out0, e0 = predictions(x, eta)
        f,Y = H.unpack(x); Lam,Dd = H.lepton_couplings(Y,sc)
        part = O.higgs_lfv_width(1,2,Dd,sc['cba'])
        fit = O.higgs_lfv_br(1,2,Y,sc['tb'],sc['cba'])
        R = [r for r in rows if r['candidate']['bp'] == bp]
        for r in R:
            assert r['candidate']['x'] == bm['x']
            assert all(r['candidate']['eta'][i] == eta[i] for i in (1,2,4))
        spans = {}
        for container, key in [('obs','h_tau_mu'), ('obs','mu_e_g'), ('obs','tau_mu_g'),
                               ('collider','BR_h_tau_mu'), ('collider','Gamma_h'), ('collider','rgg')]:
            values = [r[container][key] for r in R if r.get(container) is not None]
            spans[container+'.'+key] = dict(n=len(values), min=min(values), max=max(values),
                spread=max(values)-min(values), distinct=len(set(values)))
        targeted = []
        for r in fixture[bp]:
            q = np.array(r['candidate']['eta']); x0=x.copy(); q0=q.copy()
            c = C.quartics(sc,q); K,T = C.tensors(c,sc); st,_ = C.states(c,sc)
            pred, out, e = predictions(x,q)
            # Every tensor component and every exposed prediction input is retained/compared.
            targeted.append(dict(source=r['source'], eta=q, matrix_abs_delta=max_delta(K,K0),
                cubic_abs_delta=max_delta(T,T0), eigenstates_abs_delta=max_delta(st,st0),
                charged_trilinears_abs_delta=max_delta(D.charged_trilinears(sc,q[1],q[2],q[4]),
                                                        D.charged_trilinears(sc,eta[1],eta[2],eta[4])),
                HiggsTools_inputs_abs_delta=max_delta(pred,pred0),
                higgs_partial_widths_abs_delta=max_delta(pred['h']['partial_widths'],pred0['h']['partial_widths']),
                Gamma_h=out['Gamma_h'], BR_h_tau_mu=out['BR_h_tau_mu']))
            assert np.array_equal(x,x0) and np.array_equal(q,q0)
        # Evaluate A again after all variations, to expose a stale cache or mutable input.
        again,_,_ = predictions(x,eta)
        result['benchmarks'][bp] = dict(n_records=len(R), pass_records=sum(r['baseline_status']=='PASS' for r in R),
            stored_spans=spans, partial_width=part, fit_total_width=part/fit,
            model_total_width=out0['Gamma_h'], BR_fit=fit, BR_model=out0['BR_h_tau_mu'],
            mixed_comparison_relative=fit/out0['BR_h_tau_mu']-1,
            same_evaluator_relative_spread=spans['collider.BR_h_tau_mu']['spread']/out0['BR_h_tau_mu'],
            baseline_predictions=pred0, mass_matrix=K0, cubic_tensor=T0, targeted=targeted,
            repeat_base_abs_delta=max_delta(again,pred0))
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--records', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args(); r = audit(a.records); dump(a.output,r)
    for bp,v in r['benchmarks'].items():
        print(bp, 'records',v['n_records'], 'mixed offset',v['mixed_comparison_relative'],
              'Set A model spread',v['same_evaluator_relative_spread'])
