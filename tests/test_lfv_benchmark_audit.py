"""Independent limiting algebra used by the targeted audit, not LFV certification."""
import json
from pathlib import Path
import numpy as np
import pytest
from zee import hgmodel as H
from gate2.audit_lfv_benchmarks import texture_running, quadratic_parts

B=json.loads((Path(__file__).resolve().parents[1]/'results/benchmarks_v7batch4_NO.json').read_text())['benchmarks']


@pytest.mark.parametrize('name',['BP1_max_mueg','BP2_max_htaumu','BP5_baseline_median'])
def test_texture_zeros_are_not_protected_in_the_doublet_limit(name):
    b=B[name];sc=H.scalar_sector(b['x']);_,Y=H.unpack(b['x'])
    D=H.lepton_couplings(Y,sc)[1]
    assert D[0,1] == D[1,0] == 0
    # Ferreira/Lavoura/Silva 1001.2561 Eq. (5c), in the f=0 limit.
    # Cross-doublet terms are diagonal or proportional to the zero entries.
    reference=1.5*(D@D.conj().T@D)/(16*np.pi**2)
    beta=texture_running(D,np.zeros((3,3),complex))
    assert abs(reference[0,1]) > 0
    assert beta['beta_D_e_mu'] == pytest.approx(reference[0,1],rel=1e-12)
    assert beta['beta_D_mu_e'] == pytest.approx(reference[1,0],rel=1e-12)


def test_amplitude_decomposition_preserves_complex_interference():
    parts=dict(dipole=np.array([1+2j,3j]),vector=np.array([-2j,1.]),scalar=np.array([2.,-3j]))
    rate=lambda x:np.vdot(x,x).real
    out=quadratic_parts(parts,rate)
    for a,b in [('dipole','vector'),('dipole','scalar'),('vector','scalar')]:
        assert out['interference'][a+':'+b] == pytest.approx(2*np.vdot(parts[a],parts[b]).real)
    assert out['closure'] == 0
    assert out['total'] != sum(out['isolated'].values())
