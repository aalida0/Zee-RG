"""Stage A: physical proposals -> canonical 19-x cards by exact neutrino reconstruction, both roots, with explicit per-root status.
Statuses (never conflated; none is a physics exclusion): no_chart (physical map invalid), scalar_domain (scalar_sector penalty or x outside the original box),
sum_mass (> 0.12 eV generation limit), recon_failed (closure/Im(Y_et) failed or non-finite), yukawa_bound (reconstructed |component| > 0.1), ok.
A reconstructed 'ok' card is only a mathematical solution inside the restricted texture and box: phenomenological acceptance is decided downstream."""
import os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path[:0] = [ROOT]
from zee import hgmodel as H, inverse as I
from gate2.fast_scan import physical_inputs as P, sampling as S
from gate2.inverse_starts import pmns

SUM_MAX_EV = 0.12; FMAX = 0.1; EV = 1e-9


def eigenmasses(order, ml, dm21, dm3):
    """eV. NO: (ml, sqrt(ml^2+dm21), sqrt(ml^2+dm31)); IO: m3=ml, m2=sqrt(ml^2+|dm32|), m1=sqrt(m2^2-dm21) (corrected convention of inverse_starts)."""
    if order == "NO": return np.array([ml, np.sqrt(ml**2 + dm21), np.sqrt(ml**2 + dm3)])
    m2 = np.sqrt(ml**2 + dm3); return np.array([np.sqrt(m2**2 - dm21), m2, ml])


def target(o, i, order):
    m = eigenmasses(order, o["m_light"][i], o["dm21"][i], o["dm3"][i])
    U = pmns(o["s12"][i], o["s23"][i], o["s13"][i], o["delta"][i])
    ph = np.exp(1j * np.array([0.0, o["alpha21"][i], o["alpha31"][i]]))
    return m, U.conj() @ np.diag(m * EV * ph) @ U.conj().T      # Takagi convention of zee.neutrino


_NF = {}
def osc_chi2(M, order):
    """Exact NuFIT chi2 of the target matrix, computed as in hgmodel.evaluate (chi_osc is chi_osc**2 of this); a necessary-condition quantity because the other chi2_acc terms are >= 0."""
    from zee import nufit, neutrino as N
    if order not in _NF: _NF[order] = nufit.NuFit(order)
    ob = N.oscillation_observables(M, order)
    return float(max(_NF[order].chi2(ob["s12sq"], ob["s13sq"], ob["s23sq"], ob["dm21_eV2"], ob["dm3l_eV2"], ob["delta_deg"] % 360.), 0.0))


def stage_a(order, channel, start, n, nu, tb_max=H.TB_MAX, osc_max=None):
    """osc_max: provisional exact cut on the target's chi2_osc (must stay >= chi2_ref + window once the reference is frozen); None only records it."""
    o = S.draw(order, channel, start, n, nu, tb_max); recs = []
    for i in range(n):
        base = dict(proposal_id=str(o["proposal_id"][i]), ordering=order, channel=channel, index=start + i)
        xs, why = P.to_canonical(o["m1"][i], o["m2"][i], o["mH"][i], o["dHA"][i], o["tb"][i], o["c"][i], o["phi"][i], o["lam3"][i])
        if xs is None: recs.append(dict(base, root=-1, status="no_chart", detail=why)); continue
        x0 = np.zeros(19); x0[11:19] = xs; sc = H.scalar_sector(x0)
        if sc is None or sc["pen"] > 0 or np.any(x0[11:18] < H.LO[11:18]) or np.any(x0[11:18] > H.HI[11:18]):
            recs.append(dict(base, root=-1, status="scalar_domain")); continue
        m, M = target(o, i, order)
        if m.sum() > SUM_MAX_EV: recs.append(dict(base, root=-1, status="sum_mass", sum_mass_eV=float(m.sum()))); continue
        co = osc_chi2(M, order); base = dict(base, chi2_osc_target=co, biased_osc=bool(o["biased_osc"][i]))
        if osc_max is not None and co > osc_max: recs.append(dict(base, root=-1, status="osc_window")); continue
        for root in (0, 1):
            try: xr, ok, _ = I.reconstruct(M, sc["tb"], sc["m1"], sc["m2"], sc["mu"], root=root, y_et=float(o["y_et"][i]))
            except Exception as ex: recs.append(dict(base, root=root, status="recon_failed", detail=repr(ex)[:80])); continue
            if not ok or not np.all(np.isfinite(xr)): recs.append(dict(base, root=root, status="recon_failed")); continue
            r = dict(base, root=root, eta=o["eta"][i].tolist(), max_component=float(np.max(np.abs(xr))))
            x = x0.copy(); x[:11] = xr; r["x"] = x.tolist(); r["status"] = "ok" if r["max_component"] <= FMAX else "yukawa_bound"
            recs.append(r)
    return recs


def sampling_box(order, nsig=3.0):
    """Sampling aid from the pinned NuFIT 6.1 projection tables (the evaluated objective): per parameter the 3-sigma window (1D Delta chi2 <= 9 about the profile's
    own minimum) and, for the biased stratum, centre and 1-sigma half-width (Delta chi2 <= 1). Not a likelihood region: acceptance uses the evaluated chi2.
    theta23 is flat across the octants and sampled uniformly in its window; delta_CP likewise (NO: unconstrained at 1 sigma). Reads NuFit's cache arrays directly."""
    import zee.nufit as NFm
    z = np.load(os.path.join(NFm._CACHE, f"TByes-{order}.npz")); box = {}; g = {}
    def win(key, lvl):
        a = z[key]; y = a[:, 1] - a[:, 1].min(); w = a[y <= lvl, 0]; return float(w.min()), float(w.max()), float(a[y.argmin(), 0])
    for k, key in (("s12", "T12"), ("s13", "T13"), ("s23", "T23")):
        lo, hi, c = win(key, nsig**2); box[k] = (lo, hi); l1, h1, _ = win(key, 1.0); g[k] = (c, 0.5 * (h1 - l1))
    lo, hi, c = win("DMS", nsig**2); box["dm21"] = (10**lo, 10**hi); l1, h1, _ = win("DMS", 1.0); g["dm21"] = (10**c, 10**c * np.log(10) * 0.5 * (h1 - l1))
    lo, hi, c = win("DMA", nsig**2); box["dm3"] = tuple(sorted((abs(lo) * 1e-3, abs(hi) * 1e-3))); l1, h1, _ = win("DMA", 1.0); g["dm3"] = (abs(c) * 1e-3, 0.5 * (h1 - l1) * 1e-3)
    lo, hi, _ = win("DCP", nsig**2); box["delta_deg"] = (lo % 360.0, hi % 360.0) if hi - lo < 359 else (0.0, 360.0)
    box["gauss"] = g; return box


# ---- Stage B: cheap screen on reconstructed cards (screens, not definitive physics failures) ----
STALE = {"h_tau_mu", "h_tau_e", "tau_3mu", "tau_mumue"}      # fit-width Higgs LFV and legacy tau 3-body normalisation: recomputed at Stage D, never a Stage-B cut
LFV_SCREEN = {"mu_e_g", "tau_mu_g", "tau_e_g", "mu_3e", "Cr_Au"}   # legacy partial rates: screened with a margin; the audit sample must calibrate the margin
MARGIN = 10.0


def stage_b(rec, margin=MARGIN):
    """Add screen fields to a stage-A 'ok' record. Ratios obs/limit are stored so the margin can be re-cut without re-evaluating."""
    from zee import chargedbr as CB, dy as DY, flavour as FL
    x = np.array(rec["x"]); eta = np.array(rec["eta"]); order = rec["ordering"]; out = dict(rec)
    try:
        e = H.evaluate(list(x), order, eta=eta); o = e["obs"]; sc = e["sc"]
        lim = H.hard_limits(); ratios = {k: float(o[k]) / v for k, v in lim.items() if k in o}
        fails = [k for k, r in ratios.items() if k not in STALE and r > (margin if k in LFV_SCREEN else 1.0)]
        fails += ["flav_" + k for k, ok in H.flavour_cuts(o).items() if not ok]
        if abs(FL.bsg_pull(sc)) > FL.BSG_NSIGMA: fails.append("bsg")
        out.update(chi2_acc=float(e["chi2_acc"]), chi_osc=float(e["chi_osc"]), m1=float(sc["m1"]), m2=float(sc["m2"]), mA=float(sc["mA"]), mH=float(sc["mH"]), tb=float(sc["tb"]), ratios=ratios)
        if not fails:
            cb = CB.widths_and_brs(x, eta); br = cb["BR"]
            st = DY.decide(cb["m"], cb["d"], [b["enu"] for b in br], [b["munu"] for b in br], [b["taunu"] for b in br])["status"]
            out["DY"] = st
            if st not in ("PASS", "NOT_TESTED"): fails.append("DY")
        out["screen"] = "pass" if not fails else "fail:" + ",".join(fails)
    except Exception as ex:
        out["screen"] = "eval_error"; out["detail"] = repr(ex)[:120]
    return out
