"""Nondegenerate two-state pole-mixing diagnostics with the repository Pi sign.
Tests an affine momentum self-energy exactly; not a full gauge-renormalisation scheme.
"""
import numpy as np

def field_terms(mi2,mj2,pi_at_i,pi_at_j,pi_at_s0):
    """Gamma(s)=s I-D-[Pi(s)-Pi(s0)] + field terms.
    At the j pole, deltaZ_ij=2 R(mj^2)/(mj^2-mi^2); conversely for ji.
    All Pi values include 1/(16*pi^2).
    """
    gap=mj2-mi2
    if abs(gap)<1e-8*max(abs(mi2),abs(mj2),1.):
        raise ValueError("near-degenerate states: nondegenerate expansion invalid")
    return 2*(pi_at_j-pi_at_s0)/gap,-2*(pi_at_i-pi_at_s0)/gap

def test_affine_mixing():
    a,b=1.5e4,.012; mi2,mj2=125.5**2,1800.**2
    pi=lambda s:a+b*s
    for s0,expected in [(mi2,(2*b,0.)),((mi2+mj2)/2,(b,b)),(mj2,(0.,2*b))]:
        zi,zj=field_terms(mi2,mj2,pi(mi2),pi(mj2),pi(s0))
        np.testing.assert_allclose([zi,zj],expected,atol=1e-14)
        # Each independent external leg condition is satisfied, not just at s0.
        assert abs(-(pi(mj2)-pi(s0))+.5*(mj2-mi2)*zi)<1e-9
        assert abs(-(pi(mi2)-pi(s0))+.5*(mi2-mj2)*zj)<1e-9
    # Momentum terms can grow as M^2 without the field normalization growing.
    assert abs(pi(mj2)-pi(mi2))>3e4

if __name__=='__main__':
    test_affine_mixing();print('Affine two-state check passed (no full-model claim).')
