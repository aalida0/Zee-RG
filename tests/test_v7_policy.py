import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(__file__)), "gate2"))
from v7_policy import NOMINAL, STRESS, matching_assessment, screen_counts


def rows(scale=12.5):
    return {k: dict(status="physical_failure", log10=scale, complex_flow=True)
            for k in NOMINAL+STRESS}


def test_stress_failure_is_not_a_nominal_veto():
    c = rows()
    c[STRESS[0]] = dict(status="boundary_failure", log10=-1)
    a = matching_assessment(c, rows(), 12.)
    assert a["classification"] == "CROSS_CHECKED"
    assert a["cross_checked_tier"] == "PASS"
    assert a["central_stress"]["status"] == "FAIL"
    assert a["central"]["log10"] == 12.5


def test_central_only_requires_attempted_ep():
    e = rows()
    e[NOMINAL[0]] = dict(status="match_failed", log10=None)
    a = matching_assessment(rows(), e, 12.)
    assert a["classification"] == "CENTRAL_ONLY"
    assert a["cross_checked_tier"] == "UNRESOLVED"
    assert matching_assessment(rows(), {}, 12.)["classification"] == "UNRESOLVED"


def test_physical_disagreement_and_no_top_only_fallback():
    assert matching_assessment(rows(), rows(11.), 12.)["classification"] == "PRESCRIPTION_DEPENDENT"
    c = rows()
    c[NOMINAL[0]]["complex_flow"] = False
    assert matching_assessment(c, rows(), 12.)["cross_checked_tier"] == "UNRESOLVED"
    c = rows()
    c[NOMINAL[0]] = dict(status="numerical_stop", log10=15., complex_flow=True)
    assert matching_assessment(c, rows(), 12.)["central"]["log10"] is None


def test_screen_sign_and_denominators():
    def row(s, v):
        return dict(candidate=dict(screen=s), baseline_status="PASS",
                    tiers={"10.0": matching_assessment(rows(v), rows(v), 10.)})
    counts = screen_counts([row(9., 11.), row(11., 9.), row(11., 12.)], 10.)
    assert counts["fn"] == counts["fp"] == counts["tp"] == 1
    assert counts["P_reject_given_valid"] == .5
    assert counts["max_observed_underestimation"] == 2.
