"""KKO scalar overlap assembly tests; no claim of benchmark penguin coverage."""
import numpy as np
import pytest
from zee import lfv_full as L

Z={(a,b):0j for a in 'LR' for b in 'LR'}
Q={q:dict(Z) for q in 'ud'}


@pytest.mark.parametrize('target,expected', [('Al',(0.0155,0.0167)),('Au',(0.0614,0.0918))])
def test_published_scalar_overlaps_and_coherent_chirality(target,expected):
    assert L.NUC[target]['S'] == expected
    c=1e-12*(1+2j)
    cs={'L':{'p':0j,'n':0j},'R':{'p':c,'n':0j}}
    amp=L.conversion_amplitudes(Q,0,1e-10,target,cs)
    assert amp['L']['scalar'] == pytest.approx(-(np.sqrt(2)/L.GF)*c*expected[0],rel=1e-14)
    assert amp['R']['scalar'] == 0
    r=L.conversion_rate(Q,0,1e-10,target,CSN=cs)
    naive=L.conversion_rate(Q,0,1e-10,target)+L.conversion_rate(Q,0,0,target,CSN=cs)
    assert r != naive
    pref=2*L.GF**2*L.M[1]**5/L.NUC[target]['cap']
    assert r == pytest.approx(pref*abs(amp['L']['dipole']+amp['L']['scalar'])**2,rel=1e-14)


def test_scalar_vector_cancellation_and_opposite_chirality_do_not_interfere():
    q={k:dict(Z) for k in 'ud'}; q['u'][('L','L')]=2e-12
    vector=L.conversion_amplitudes(q,0,0,'Au')['L']['vector']
    c=vector*L.GF/np.sqrt(2)/L.NUC['Au']['S'][0]
    cs={'L':{'p':0j,'n':0j},'R':{'p':c,'n':0j}}
    assert L.conversion_rate(q,0,0,'Au',CSN=cs) < 1e-40
    cs={'R':{'p':0j,'n':0j},'L':{'p':c,'n':0j}}
    assert L.conversion_rate(q,0,0,'Au',CSN=cs) == pytest.approx(2*L.conversion_rate(q,0,0,'Au'))


def test_heavy_quark_matching_and_zero_limit_with_explicit_inputs():
    masses=dict(u=.002,d=.005,s=.1,c=1.3,b=4.2,t=173.)
    fT={n:dict(u=.02,d=.03,s=.04) for n in 'pn'}
    # A scalar coupling proportional to m_q: exact LO heavy-flavour trace result.
    cs={X:{q:1e-10*m for q,m in masses.items()} for X in 'LR'}
    got=L.nucleon_scalar_coefficients(cs,masses,fT,dict(p=1.,n=2.))
    expected=1e-10*(.09+2/9*.91)
    assert got['R']['p'] == pytest.approx(expected)
    assert got['L']['n'] == pytest.approx(2*expected)
    zero=L.nucleon_scalar_coefficients({X:{q:0 for q in masses} for X in 'LR'},masses,fT,dict(p=1.,n=2.))
    assert all(v==0 for a in zero.values() for v in a.values())


def test_missing_penguins_cannot_be_promoted_by_parametric_estimate():
    from gate2.omitted_lfv_bounds import estimate
    import json
    from pathlib import Path
    b=json.loads((Path(__file__).resolve().parents[1]/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']['BP2_max_htaumu']
    e=estimate(b['x'],b['eta'],dict(mu_3e=b['mu3e'],CR_Au=b['crau']))
    assert e['status']=='UNRESOLVED' and e['mu_3e']['status']=='UNRESOLVED'
