import os, sys
import numpy as np
import pytest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, ROOT + "/gate1", ROOT + "/gate2"]
os.environ.setdefault("ZEE_INPUTS", "modern2026")
from zee import rgstatus as S


def test_variant_class_agrees_with_cert():
    import cert
    for f in (None, "None", "start:BFB", "match_failed", "integration", "nonfinite", "BFB?", "BFB", "unitarity", "perturbativity", "yukawa"):
        assert S.variant_class(f) == cert.variant_status(f)
    assert tuple(S.FULL) == tuple(cert.FULL)


def test_strict_lambda_h_and_bfb_bands():
    assert S.bfb_class(0.5, 0.0) == "FAIL" and S.bfb_class(0.5, -1e-9) == "FAIL"        # lambda_h = 0 is not accepted
    assert S.bfb_class(-2e-6, 0.3) == "FAIL" and S.bfb_class(5e-7, 0.3) == "UNRESOLVED" and S.bfb_class(-5e-7, 0.3) == "UNRESOLVED"
    assert S.bfb_class(0.005, 0.3) == "OK"        # below the scan margin 0.02 but physically bounded: the margin is policy, not a failure criterion
    assert S.VRED_POLICY == 0.02 and S.BFB_TOL < S.VRED_POLICY


def test_duplicate_labels_are_grouped_with_provenance():
    g = S.unique_variants(ml=150.0, mh=200.0)
    assert sum(len(v) for v in g.values()) == 13 and len(g) < 13
    dup = [v for v in g.values() if len(v) > 1]
    assert any({"match_x0.5", "match_x1"} <= set(v) for v in dup)               # both clamp at m_t
    assert any({"matchH_x0.5", "match_x1"} <= set(v) for v in dup)
    g2 = S.unique_variants(ml=800.0, mh=1200.0)
    assert len(g2) == 13                                                         # no clamping at high masses: all distinct


def _vars(over=None):
    v = {l: None for l in S.FULL}; v.update(over or {}); return v


def test_nominal_and_stress_separation():
    v = _vars(); sc = {l: 14.0 for l in v}
    assert S.nominal_status(v) == "NOMINAL_COMPLETE"
    assert S.stress_status(v, sc, 12.0, 800.0, 1200.0)[0] == "STRESS_PASS"
    v2 = _vars({"match_x2": "perturbativity"}); sc2 = dict(sc, **{"match_x2": 11.5})
    assert S.stress_status(v2, sc2, 12.0, 800.0, 1200.0)[0] == "STRESS_FAIL"
    assert S.nominal_status(v2) == "NOMINAL_COMPLETE"                            # a stress failure does not remove nominal completeness
    v3 = _vars({"sm_gs_0.97": "integration"})
    assert S.stress_status(v3, sc, 12.0, 800.0, 1200.0)[0] == "STRESS_UNRESOLVED"
    assert S.stress_status(_vars({"match_x1": "start:unitarity"}), sc, 12.0, 800.0, 1200.0)[0] == "STRESS_FAIL"
    v4 = _vars({"default": "match_failed"})
    assert S.nominal_status(v4) == "NOMINAL_MATCH_FAILED"


def test_physical_failure_dominates_unresolved():
    v = _vars({"match_x2": "BFB", "sm_gs_0.97": "integration"}); sc = {l: 14.0 for l in v}; sc["match_x2"] = 9.0
    assert S.stress_status(v, sc, 12.0, 800.0, 1200.0)[0] == "STRESS_FAIL"


def test_ceiling_below_target_is_not_a_pass():
    v = _vars(); sc = {l: 16.0 for l in v}; sc["qscale_0.9"] = 11.0               # a ceiling at 1e11 cannot certify 1e12
    assert S.stress_status(v, sc, 12.0, 800.0, 1200.0)[0] == "STRESS_UNRESOLVED"


def test_trilinear_indicators_and_unfrozen_thresholds():
    ind = S.trilinear_indicators(dict(mu=719.3, m1=611.9, m2=900.0))
    assert ind["eps_loop"] == pytest.approx(719.3**2/(16*np.pi**2*611.9**2)) and ind["eps_scatt"] > ind["eps_loop"]
    assert S.trilinear_status(ind) in ("CONTROLLED", "UNCONTROLLED")   # frozen by results/v2/pilot_freeze.json
    assert S.trilinear_status(ind, None) == S.trilinear_status(ind)
    assert S.trilinear_status(ind, dict(eps_loop=0.1, eps_scatt=0.1, dlam=0.1)) == "CONTROLLED"
    assert S.trilinear_status(S.trilinear_indicators(dict(mu=2.3e6, m1=600.0, m2=900.0)), dict(eps_loop=0.1, eps_scatt=0.1, dlam=0.1)) == "UNCONTROLLED"
