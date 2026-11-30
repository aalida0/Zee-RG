"""V5 P0.5 status layer on top of gate2/cert.py (which classifies each boundary variant): nominal / stress separation, duplicate boundary labels,
strict lambda_h > 0, numerical BFB tolerance versus the scan margin, and the trilinear / hierarchy control indicators.

Categories of one RG result (single source: gate2/cert.variant_status):
  physical_failure   first crossing of BFB / unitarity / perturbativity / Yukawa found by bisection  -> carries a scale, may fail a requested cutoff
  ceiling            no failure up to 1e16 GeV (right-censored)                                       -> carries a lower bound
  boundary_failure   a condition is violated already at the matching scale                            -> no scale, point fails
  match_failed       the threshold-matching root did not converge                                      -> unresolved (never a cutoff)
  numerical_stop     solver stop / non-finite coupling                                                  -> unresolved (a demonstrated prefix, never a cutoff)
  unresolved         BFB margin within BFB_TOL of zero                                                  -> unresolved
Nominal result  = the default boundary variant alone (NOMINAL_COMPLETE when it carries a scale or a ceiling).
Stress result   = all distinct boundary variants against a target scale:
  STRESS_FAIL        some distinct variant has a physical failure below the target (a physical statement, whatever the other variants do)
  STRESS_UNRESOLVED  no physical failure below the target, but some variant carries no scale (boundary/matching/numerical/borderline) or is a ceiling below... never a pass
  STRESS_PASS        every distinct variant carries a scale or ceiling >= the target
"""
import numpy as np

BFB_TOL = 1e-6         # |V_red| below this is numerically unresolved (same value as gate2/bench.BFB_TOL)
VRED_POLICY = 0.02     # scan-level margin: decides only when the fine BFB grid is needed (gate1/lmax2._bfb); not a physical criterion
ELIGIBLE = ("physical_failure", "ceiling")
FULL = ('default', 'match_x0.5', 'match_x1', 'match_x2', 'matchH_x0.5', 'matchH_x1', 'matchH_x2', 'qscale_1.1', 'qscale_0.9',
        'sm_yt_1.02', 'sm_yt_0.98', 'sm_gs_1.03', 'sm_gs_0.97')
MU_TOP = 172.5


def variant_class(fail):
    """same semantics as gate2/cert.variant_status (duplicated here so that this module has no gate2 dependency; tests check agreement)"""
    f = None if fail is None else str(fail)
    if f is None or f == "None": return "ceiling"
    if f in ("start:BFB?", "start:nonfinite", "start:integration"): return "unresolved"
    if f.startswith("start"): return "boundary_failure"
    if f == "match_failed": return "match_failed"
    if f in ("integration", "nonfinite"): return "numerical_stop"
    if f == "BFB?": return "unresolved"
    return "physical_failure"


def bfb_class(vred, lh):
    """'FAIL' (physical): lambda_h <= 0 (strict positivity of the singlet quartic is required for the reduction to be valid) or V_red < -BFB_TOL;
    'UNRESOLVED': |V_red| <= BFB_TOL; 'OK' otherwise.  The scan margin VRED_POLICY is NOT used here."""
    if not lh > 0: return "FAIL"
    if vred < -BFB_TOL: return "FAIL"
    if vred <= BFB_TOL: return "UNRESOLVED"
    return "OK"


def boundary_signature(label, ml, mh):
    """hashable description of the boundary problem a label defines (ml: lightest of m_1+, m_A, m_H; mh: heaviest of m_H, m_A, m_2+): labels with the same
    signature are the same RG problem (the matching scale is clamped at m_t) and must not be counted twice"""
    tl = round(float(np.log(ml)), 12)
    if label == "default": return ("G0", tl, 1.0, 1.0, 1.0)
    if label.startswith("matchH_"): return ("SM", round(max(MU_TOP, mh*float(label.split("_x")[1])), 9), 1.0, 1.0, 1.0)
    if label.startswith("match_"): return ("SM", round(max(MU_TOP, ml*float(label.split("_x")[1])), 9), 1.0, 1.0, 1.0)
    if label.startswith("qscale_"): return ("G0", tl, float(label.split("_")[1]), 1.0, 1.0)
    if label.startswith("sm_"):
        kind, k = label.split("_")[1], float(label.split("_")[2])
        return ("SM", round(max(MU_TOP, ml), 9), 1.0, k if kind == "yt" else 1.0, k if kind == "gs" else 1.0)
    raise ValueError(label)


def unique_variants(ml, mh, labels=FULL):
    """{signature: [labels]} with provenance; the number of independent boundary problems is len(result)"""
    g = {}
    for lab in labels: g.setdefault(boundary_signature(lab, ml, mh), []).append(lab)
    return g


def nominal_status(variants):
    """variants: {label: fail string or None} (cert convention).  NOMINAL_COMPLETE when the default variant carries a scale or a ceiling."""
    c = variant_class(variants["default"])
    return "NOMINAL_COMPLETE" if c in ELIGIBLE else "NOMINAL_" + c.upper()


def stress_status(variants, scales, target, ml=None, mh=None):
    """variants {label: fail}, scales {label: log10 first-failure scale or None}, target log10 scale.  Duplicate labels (ml, mh given) are counted once.
    Returns (status, detail) with detail listing the classes per distinct boundary."""
    labs = list(variants)
    groups = unique_variants(ml, mh, labs) if ml is not None else {i: [l] for i, l in enumerate(labs)}
    cls = {}
    for sig, ls in groups.items():
        l0 = ls[0]; cls[l0] = (variant_class(variants[l0]), scales.get(l0), ls)
    phys_below = [l for l, (c, s, _) in cls.items() if c == "physical_failure" and s is not None and s < target]
    if phys_below: return "STRESS_FAIL", {"physical_below_target": phys_below, "classes": cls}
    bad = [l for l, (c, s, _) in cls.items() if c not in ELIGIBLE or (c == "ceiling" and s is not None and s < target)]
    if any(c == "boundary_failure" for c, _, _ in cls.values()): return "STRESS_FAIL", {"boundary_failure": [l for l, (c, _, _) in cls.items() if c == "boundary_failure"], "classes": cls}
    if bad: return "STRESS_UNRESOLVED", {"no_valid_scale": bad, "classes": cls}
    return "STRESS_PASS", {"classes": cls}


def trilinear_indicators(sc, M=None):
    """hierarchy / trilinear control of the one-loop matching: eps_loop = mu^2/(16 pi^2 M^2), eps_scatt = mu^2/(16 pi M^2), dlam = mu^4/(16 pi^2 M^4),
    M = the lighter charged-scalar mass unless given.  Thresholds are NOT set here: they are frozen from the pilot (TRILINEAR_THRESHOLDS)."""
    mu = abs(float(sc["mu"])); M = float(min(sc["m1"], sc["m2"]) if M is None else M)
    return dict(M=M, mu=mu, eps_loop=mu**2/(16*np.pi**2*M**2), eps_scatt=mu**2/(16*np.pi*M**2), dlam=mu**4/(16*np.pi**2*M**4))


def _load_freeze():
    import json, pathlib
    f = pathlib.Path(__file__).resolve().parent.parent/"results"/"v2"/"pilot_freeze.json"
    return json.loads(f.read_text()) if f.exists() else None


FREEZE = _load_freeze()
TRILINEAR_THRESHOLDS = FREEZE["trilinear_thresholds"] if FREEZE else None      # results/v2/pilot_freeze.json; None = not frozen


def trilinear_status(ind, thr=None):
    thr = TRILINEAR_THRESHOLDS if thr is None else thr
    if thr is None: return "NOT_FROZEN"
    return "CONTROLLED" if all(ind[k] <= thr[k] for k in ("eps_loop", "eps_scatt", "dlam")) else "UNCONTROLLED"
