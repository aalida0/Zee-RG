"""NO/IO implementation test, not a phenomenological witness."""
import os,sys
from pathlib import Path
import numpy as np
import pytest
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'gate2')]
from inverse_starts import pmns,masses,DM21,DM31_NO,DM32_IO
from zee import neutrino as N,inverse as I

@pytest.mark.parametrize('order',['NO','IO'])
@pytest.mark.parametrize('root',[0,1])
def test_inverse_target_ordering(order,root):
    angles=(.306,.56,.022);delta=1.19
    U=pmns(*angles,delta);m=masses(order,.005)
    phases=np.exp(1j*np.array([0.,.42,-.8]))
    M=U.conj()@np.diag(m*phases*1e-9)@U.conj().T
    p,ok,Mp=I.reconstruct(M,.44,480.,920.,600.,root=root,y_et=1e-6)
    assert ok
    back=I.forward(p,.44,480.,920.,600.)
    np.testing.assert_allclose(back,Mp,rtol=1e-9,atol=1e-21)
    a=N.oscillation_observables(back,order)
    np.testing.assert_allclose([a['s12sq'],a['s23sq'],a['s13sq']],angles,atol=1e-9)
    assert abs(a['dm21_eV2']-DM21)<1e-10
    assert abs(a['dm3l_eV2']-(DM31_NO if order=='NO' else -DM32_IO))<1e-10
    assert abs(((a['delta_deg']-np.degrees(delta)+180)%360)-180)<1e-6
    np.testing.assert_allclose(a['masses_eV'],m,atol=1e-9)
