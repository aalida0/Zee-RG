import os, sys, json, numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault('ZEE_INPUTS', 'modern2026')
sys.path[:0] = [ROOT, ROOT + '/gate1', ROOT + '/gate2']


def _w():
    d = json.load(open(os.path.join(ROOT, 'results', 'v2', 'witness_gate_record.json'))); return np.array(d['x'], float), np.array(d['eta'], float)


def test_chain_gate_uses_acceptance_statistic_and_complete_lfv():
    import campaign as C
    from zee import hgmodel as H
    x, eta = _w()
    ok, info, why = C.stage_gate(x, eta, 6.0)
    assert ok and why == 'ok'
    o = info['e']['obs']
    assert o.get('lfv_complete') == 1.0 and o['mu_3e'] < 1e-12 and o['Cr_Au'] < 7e-13   # complete validator, not the dipole-only estimate
    assert H.LFV_FULL is True                                                            # the lazy switch is restored
    assert abs(info['e']['chi2_acc'] - C.CMIN) < 1e-3                                    # the witness sits at the V2 reference value


def test_chain_gate_rejects_chi2_outside_window():
    import campaign as C
    x, eta = _w(); y = x.copy(); y[0] = 0.09 if abs(x[0]) < 0.05 else 0.0
    ok, info, why = C.stage_gate(y, eta, 6.0)
    assert not ok and why in ('chi2', 'limit', 'limit_lfv', 'higgs', 'yukawa', 'dy', 'bsg', 'hw', 'domain', 'nonfinite', 'flavour')


def test_chain_gate_includes_vacuum_test():
    import campaign as C
    x, eta = _w()
    ok, info, why = C.stage_gate(x, eta, 6.0)
    assert ok and info.get('vac_gate') == 'ok'


def test_vacuum_search_probes_charge_breaking_and_quartic_scaled_radii():
    from zee import hgmodel as H, vac
    import accept as AC
    x, eta = _w(); e = H.evaluate(list(x), 'NO', eta=eta); c = AC.quartics(e['sc'], eta)
    g = vac.global_search(c, e['sc'], nstart=20, rng=np.random.default_rng(3))
    assert g['n_charge_breaking'] >= 10 and g['status'] == 'ok'
    r1 = vac._starts(np.random.default_rng(0), 20, scales=(5.0,)); r2 = vac._starts(np.random.default_rng(0), 20, scales=(5.0, 1.7)); assert len(r2) > len(r1)
