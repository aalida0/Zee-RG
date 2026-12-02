"""Regression of v7fix_NO_19: compare the same width convention on both sides."""
import json
from pathlib import Path
import sys
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'gate2')]
from zee import hgmodel as H, cubic as C, observables as O
from gate2.validate_higgs_width import symbolic_check, predictions, max_delta
from gate2 import select_benchmarks as SB

FIX = json.loads((ROOT/'tests/fixtures/fixed_spectrum/records.json').read_text())
B = json.loads((ROOT/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']


def test_spectator_operators_have_no_quadratic_or_cubic_terms():
    assert all(v['all_derivatives_zero'] for v in symbolic_check().values())


@pytest.mark.parametrize('bp', ['BP2', 'BP5'])
def test_all_mass_matrix_and_trilinear_components_are_invariant(bp):
    bm = next(v for k,v in B.items() if k.startswith(bp+'_'))
    sc = H.scalar_sector(bm['x']); K,T = C.tensors(C.quartics(sc,bm['eta']),sc)
    # Roundoff budget from O(100) polynomial operations per finite difference,
    # not a tolerance applied to the predicted widths or stored observables.
    eps = np.finfo(float).eps
    for r in FIX[bp]:
        k,t = C.tensors(C.quartics(sc,r['candidate']['eta']),sc)
        np.testing.assert_allclose(k,K,rtol=0,atol=1000*eps*H.V**2*(1+max(abs(K).ravel())/H.V**2))
        np.testing.assert_allclose(t,T,rtol=0,atol=1000*eps*H.V*(1+max(abs(T).ravel())/H.V))


@pytest.mark.parametrize('bp', ['BP2', 'BP5'])
def test_real_higgstools_widths_match_archive_and_are_exactly_invariant(bp):
    pytest.importorskip('Higgs.predictions')
    bm = next(v for k,v in B.items() if k.startswith(bp+'_'))
    before,out,_ = predictions(bm['x'],bm['eta'])
    for r in FIX[bp]:
        after,changed,_ = predictions(bm['x'],r['candidate']['eta'])
        # Exact equality at the public width outputs: no rounding or clipping.
        assert changed['Gamma_h'] == out['Gamma_h'] == r['collider']['Gamma_h']
        assert changed['BR_h_tau_mu'] == out['BR_h_tau_mu']
        assert after['h'] == before['h']
    again,_,_ = predictions(bm['x'],bm['eta'])
    assert max_delta(again,before) == 0


@pytest.mark.parametrize('bp', ['BP2', 'BP5'])
def test_mixed_conventions_reproduce_one_percent_offset_and_normalise_record(bp):
    bm = next(v for k,v in B.items() if k.startswith(bp+'_'))
    sc=H.scalar_sector(bm['x']); _,Y=H.unpack(bm['x'])
    fit=O.higgs_lfv_br(1,2,Y,sc['tb'],sc['cba'])
    col=FIX[bp][0]['collider']; ob=dict(h_tau_mu=fit,h_tau_e=123.)
    assert 0.010 < abs(fit/col['BR_h_tau_mu']-1) < 0.011
    H.apply_higgs_widths(ob,col); H.apply_higgs_widths(ob,col)
    assert ob['h_tau_mu_fit'] == fit
    assert ob['h_tau_mu'] == col['BR_h_tau_mu']
    assert ob['Gamma_h'] == col['Gamma_h']


def test_selector_uses_recomputed_values_and_final_collider_width(tmp_path):
    r=FIX['BP2'][0]
    v=dict(candidate=dict(x=r['candidate']['x'],eta=r['candidate']['eta'],sampling='baseline_archive',
                          screen=12,obs=dict(mu_e_g=999,tau_mu_g=999,h_tau_mu=999)),
           baseline=dict(obs=r['obs'],sc=r['sc'],collider=r['collider']),
           lfv_included=dict(mu_3e=1e-16,CR_Au=1e-16),
           tiers={'12.0':dict(classification='CROSS_CHECKED',central=dict(status='PASS',log10=12))})
    (tmp_path/'cand_1146.json').write_text(json.dumps(v))
    got=SB.load(tmp_path)[0]
    assert got['meg'] == r['obs']['mu_e_g']
    assert got['htm'] == r['collider']['BR_h_tau_mu']


def test_final_higgs_width_includes_an_open_scalar_channel(monkeypatch):
    pytest.importorskip('Higgs.predictions')
    import hcoll
    bm=next(v for k,v in B.items() if k.startswith('BP2_'))
    orig=hcoll.CU.scalar_widths
    def open_channel(c,sc):
        w,st,t=orig(c,sc); w['h_AA']=0.01
        return w,st,t
    monkeypatch.setattr(hcoll.CU,'scalar_widths',open_channel)
    p,out,_=hcoll.build_predictions(bm['x'],bm['eta'])
    h=p.particle('h')
    assert out['Gamma_h'] == h.totalWidth() > 0.01
    assert out['BR_h_tau_mu'] == h.br(hcoll.HP.Decay.mutau)
