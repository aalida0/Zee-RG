"""Focused numerical and status checks for the restricted fixed-order evaluator."""
import json
from pathlib import Path
import numpy as np
import pytest
from zeerg_headline_fixed_order import (screen,inputs,three_body,conversion,exact_dipoles,GF,WIDTH,ALPHA,cx)
from zeerg_tau3l_tree_audit import integrate
HERE=Path(__file__).resolve().parent
ML=np.array([.00051099895,.1056583755,1.77686]); Z=np.zeros((2,2),complex); A0=np.zeros(2,complex)

def test_missing_or_unresolved_is_never_pass():
    s=screen({'mu_e_g':1e-14,'mu_3e':float('nan'),'tau_mu_g':1e-6})
    assert s['mu_e_g']['status']=='BELOW_LIMIT_INCLUDED'
    assert s['mu_3e']['status']==s['tau_mu_g']['status']=='FAIL_INCLUDED'
    assert s['h_tau_mu']['status']=='NOT_EVALUATED'

@pytest.mark.parametrize('ch',[(0,0,0),(1,1,1),(0,1,1),(1,0,0)])
def test_tree_dipole_phase_space_against_previous_reference(ch):
    C=np.array([[1e-10+2e-10j,2e-9j],[3e-10,1e-10j]]); A=np.array([1e-10j,2e-10]); Cx=C if ch[0]==ch[1] else Z; Ax=A if ch[0]==ch[1] else A0
    g=integrate(ML[2],ML,ch,C,Cx,A,Ax,n=4).real
    r=three_body(ML,2,ch,C,Z,Cx,Z,A,Ax,n=4)
    assert r['contact']==pytest.approx(g[0,0],rel=1e-10,abs=0)
    assert r['dipole']==pytest.approx(g[1,1],rel=1e-10,abs=0)
    assert r['interference']==pytest.approx(2*g[0,1],rel=1e-10,abs=0)
    assert r['total']==pytest.approx(g.sum(),rel=1e-10,abs=0)

@pytest.mark.parametrize('xy,den',[( (0,0),24),((0,1),12)])
def test_no_extra_quarter_in_tree_normalization(xy,den):
    c=Z.copy();c[xy]=1
    r=three_body(np.array([.001,.001,1.]),2,(0,0,0),c,Z,c,Z,A0,A0,n=6)
    expected=1/(512*np.pi**3*WIDTH*den)
    assert r['total']==pytest.approx(expected,rel=5e-5)


def test_conversion_complex_interference():
    sm={'up_masses':[.002,1.3,172.5],'down_masses':[.004,.09,4.2],'fT':{'p':{'u':.02,'d':.03,'s':.04},'n':{'u':.02,'d':.03,'s':.04}},'mN':{'p':.938,'n':.94}}
    v=np.array([[1j,2.],[3j,4.]])*1e-13;sc=np.array([3j,4.])*1e-12;A=np.array([1e-12+2e-12j,3e-12j])
    r=conversion({'u':v,'d':v*.5},{q:sc for q in 'udscbt'},A,ML,sm)
    for x in r.values():
        assert x['total']==pytest.approx(sum(x['isolated'].values())+sum(x['interference'].values()),rel=1e-12,abs=0)
        assert x['total']>=0
        assert any(abs(z)>0 for z in x['interference'].values())


def test_benchmark_output_and_dipole_reference():
    r=json.loads((HERE/'zeerg_headline_fixed_order_results.json').read_text())
    assert r['status']=='UNRESOLVED_FIXED_ORDER_SUBSET' and len(r['cases'])==3
    for b in r['cases'].values():
        assert b['overall']=='UNRESOLVED' and b['omitted']
        assert b['archived_dipole_relative']<1e-6
        for x in b['screen'].values():assert x['status'] in ('BELOW_LIMIT_INCLUDED','NOT_EVALUATED')
        for x in b['tau_three_body'].values():assert x['total']>=0
