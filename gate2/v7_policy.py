"""V7 pilot: nominal eligibility never depends on artificial stress variants."""
import math

NOMINAL = ("default", "match_x0.5", "match_x1", "match_x2",
           "matchH_x0.5", "matchH_x1", "matchH_x2",
           "sm_yt_1.02", "sm_yt_0.98", "sm_gs_1.03", "sm_gs_0.97")
STRESS = ("qscale_1.1", "qscale_0.9")
TIERS = (6., 8., 10., 11., 12.)
CENTRAL = "full-hpole-sym"
ELIGIBLE = ("physical_failure", "ceiling")
NUMERICAL = ("match_failed", "numerical_stop", "unresolved")


def variant_summary(records, labels, target):
    rows = {k: records.get(k, {}) for k in labels}
    missing = [k for k in labels if k not in records]
    defined = {k: r["log10"] for k, r in rows.items()
               if r.get("complex_flow") is True
               and r.get("status") in ELIGIBLE
               and r.get("log10") is not None
               and math.isfinite(r["log10"]) and r["log10"] >= 0}
    bad = [k for k, r in rows.items() if r.get("status") == "boundary_failure"
           or (k in defined and r["status"] == "physical_failure" and defined[k] < target)]
    complete = len(defined) == len(labels)
    reach = min(defined.values()) if complete else None
    status = "FAIL" if bad else ("PASS" if complete and reach >= target else "UNRESOLVED")
    numerical_only = (not missing and not complete and not bad and
                      all(k in defined or rows[k].get("status") in NUMERICAL for k in labels))
    return dict(complete=complete, log10=reach, status=status, missing=missing,
                physical_failures=bad, numerical_only=numerical_only,
                statuses={k: r.get("status", "NOT_RUN") for k, r in rows.items()})


def matching_assessment(central, ep, target):
    c = variant_summary(central, NOMINAL, target)
    e = variant_summary(ep, NOMINAL, target)
    if c["status"] == "PASS" and e["status"] == "PASS":
        label = "CROSS_CHECKED"
    elif c["status"] == "PASS" and e["numerical_only"]:
        label = "CENTRAL_ONLY"
    elif {c["status"], e["status"]} == {"PASS", "FAIL"}:
        label = "PRESCRIPTION_DEPENDENT"
    elif c["complete"] and e["complete"] and c["status"] == e["status"] == "FAIL":
        label = "CROSS_CHECKED"  # complete matching, but neither reaches this tier
    else:
        label = "UNRESOLVED"
    eligible = "PASS" if c["status"] == e["status"] == "PASS" else (
        "FAIL" if "FAIL" in (c["status"], e["status"]) else "UNRESOLVED")
    return dict(classification=label, central=c, ep=e, cross_checked_tier=eligible,
                cross_checked_log10=min(c["log10"], e["log10"]) if c["complete"] and e["complete"] else None,
                central_stress=variant_summary(central, STRESS, target),
                ep_stress=variant_summary(ep, STRESS, target))


def wilson(k, n):
    if not n:
        return None
    z = 1.959963984540054
    p = k / n
    den = 1 + z*z/n
    mid = (p + z*z/(2*n))/den
    half = z*math.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    return [max(0., mid-half), min(1., mid+half)]


def screen_counts(records, target, offset=0.0):
    """Descriptive counts within ONE pilot stratum, not model probabilities."""
    out = dict(tp=0, tn=0, fp=0, fn=0, unresolved=0)
    under = []
    for r in records:
        a = r.get("tiers", {}).get(str(target), {})
        truth = a.get("cross_checked_tier", "UNRESOLVED")
        if r.get("baseline_status") == "FAIL":
            truth = "FAIL"
        elif r.get("baseline_status") != "PASS":
            truth = "UNRESOLVED"
        s = r.get("candidate", {}).get("screen")
        if s is None or not math.isfinite(s) or truth == "UNRESOLVED":
            out["unresolved"] += 1
            continue
        admitted = s >= target - offset   # screen is admitted within `offset` decades of the tier
        out[("tp" if admitted else "fn") if truth == "PASS" else ("fp" if admitted else "tn")] += 1
        v = a.get("cross_checked_log10")
        if v is not None and truth == "PASS":
            under.append(max(0., v-s))
    out["max_observed_underestimation"] = max(under) if under else None
    out["P_reject_given_valid"] = out["fn"]/(out["fn"]+out["tp"]) if out["fn"]+out["tp"] else None
    out["P_valid_given_reject"] = out["fn"]/(out["fn"]+out["tn"]) if out["fn"]+out["tn"] else None
    out["reject_given_valid_Wilson"] = wilson(out["fn"], out["fn"]+out["tp"])
    out["valid_given_reject_Wilson"] = wilson(out["fn"], out["fn"]+out["tn"])
    return out
