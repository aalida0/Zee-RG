"""Supplemental tau LFV channels for scan cards (conditional, never a PASS): tau 3-body physical-scalar subset (zero-momentum penguins, tree and ordered boxes)
and the six single-pseudoscalar tau channels (tree A exchange, LO heavy anomaly). Reuses external/sarah/zeerg_lfv_remaining_audit.py unchanged.
Ratios are rate/HFLAV-2023 limit of that subset only; the subset is not a bound on the full rate (omitted pieces, interference), so a ratio > 1 is reported, not used as a cut."""
import sys
from pathlib import Path
import numpy as np
from zee import hgmodel as H, lfv_full as LF
from gate2.lfv_fixed_order import model_point

def _audit():
    p = str(Path(__file__).resolve().parents[1] / "external" / "sarah")
    sys.path.insert(0, p)
    try:
        import zeerg_lfv_remaining_audit as A
    finally:
        sys.path.remove(p)
    return A

def supplemental(x, eta, out):
    """out = zee.lfv_full.fixed_order_observables(...) of the same card (its tau amplitudes/three-body are the audit's `prior`)."""
    A = _audit(); sc = H.scalar_sector(x); f, Y = H.unpack(x); _, Dd = H.lepton_couplings(Y, sc)
    b = model_point(sc, f, Dd, eta, H.MH); v, ml = LF.V, LF.M
    D, F, Z, P, L, data = A.inputs(b, v, ml); m = b["masses"]; Q = min(m[p] for p in ("H", "A", "h1"))
    prior = dict(tau_gamma_amplitudes=out["tau_gamma_amplitudes"], tau_three_body=out["tau_three_body"])
    ps = A.pseudoscalars(b, v, ml, D); ts = A.tau_subset(b, ml, D, F, Z, P, L, data, prior, Q)
    r3 = {k: float(d["ratio"]) for k, d in ts.items()}; rp = {k: float(d["ratio"]) for k, d in ps.items()}
    return dict(tau3_ratio=r3, pseudoscalar_ratio=rp, max_tau3=max(r3.values()), max_pseudoscalar=max(rp.values()),
                subset_exceeds_limit=bool(max(max(r3.values()), max(rp.values())) > 1.0), semantics="conditional subset ratios; no PASS/FAIL promotion")
