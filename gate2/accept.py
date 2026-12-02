import os
"""The single acceptance gate used by screen.py, envlocal.py, bm_records.py, reopt_bench.py and benchmarks.py.
The statistic is hgmodel.evaluate(x, eta)['chi2'] (the free quartics eta enter R_gamma_gamma and the Barr-Zee
charged-scalar loops); the same number is stored and reported. Every individual cut is recorded.

accept(x, eta, cmin, ...) -> dict(status in PASS/FAIL/UNRESOLVED, accepted (== PASS), chi2, cuts, unresolved, ...)
Fail-closed rules:
  * a point outside the declared parameter domain FAILS;
  * if the collider tests are not run (collider=False or the Higgs module is missing) the status is UNRESOLVED, never PASS;
  * the Drell-Yan screen returns FAIL / UNRESOLVED / PASS (zee/dy.py);
  * B -> X_s gamma is a hard cut (2 sigma around the HFLAV average, zee/flavour.py);
  * `accepted` is the conjunction of every cut that was evaluated and requires an empty `unresolved` list.
  * `validity`: the RG cutoff cut exists only if logL is given; without it the record states validity='not certified'."""
import sys, numpy as np
_R = __import__('os').path.dirname(__import__('os').path.dirname(__import__('os').path.abspath(__file__)))
sys.path.insert(0, _R); sys.path.insert(0, _R + '/gate1'); sys.path.insert(0, _R + '/gate2')
from zee import hgmodel as H, vac, flavour as FL, chargedbr as CB, dy as DY, dipfull as DF
import lmax2 as L
from scan_order import ordering as scan_ordering

_HSREF = {125.5: 153.72, 125.13: 152.05}     # SM-like HiggsSignals chi2 (gate2/hsref.py reproduces them); the table avoids importing the Higgs module here
if round(H.MH, 2) in _HSREF: HSREF = _HSREF[round(H.MH, 2)]
else:
    import hsref as _hsref; HSREF = round(_hsref.sm_like_chi2(H.MH), 2)
DCHI2 = 10.0 if H.STAT_V2 else 3.84   # generation window (V6/V7); the HiggsSignals margin is HS_DCHI2
HS_DCHI2 = 3.84
DCHI2_GEN = DCHI2                  # V6 P0.6: generation window of chi2_acc above the reference; nested classes below are SENSITIVITY classes (not confidence levels), assigned after final validation
DCHI2_NESTED = (3.84, 6.0, 10.0)


def chi2_class(chi2, cmin):
    """tightest nested class of Delta chi2 = chi2 - cmin: 'D3.84', 'D6', 'D10' or None (outside the generation window)"""
    d = chi2 - cmin
    for lim, nm in ((3.84, 'D3.84'), (6.0, 'D6'), (10.0, 'D10')):
        if d <= lim: return nm
    return None


H_TAU_E = 0.0020; H_TAU_MU = H.H_TAU_MU_LIMIT
# HiggsSignals reference: the SM-like value of the same dataset and tool (159 observables; 153.72 at 125.5 GeV, 152.05 at the PDG 2026 mass 125.13 GeV); a point passes if it is not worse than the SM-like value by more than 3.84
SQ4PI = np.sqrt(4*np.pi)
FMAX = 0.1                                   # |f|, |Y2| components (declared domain of the paper)
ETA_MAX = 3.0                                # |free quartics|


def in_domain(x, eta):
    """Declared parameter domain; returns list of violated items (empty = inside)."""
    x = np.asarray(x, float); eta = np.asarray(eta, float); bad = []
    if x.shape != (19,) or eta.shape != (6,): return ['shape']
    if not np.all(np.isfinite(x)) or not np.all(np.isfinite(eta)): return ['nonfinite']
    if np.abs(x[:11]).max() > FMAX*(1 + 1e-9): bad.append('yukawa>%g' % FMAX)
    if not (np.log(0.3) - 1e-9 <= x[11] <= np.log(H.TB_MAX) + 1e-9): bad.append('tanb')
    if not (2 - 1e-9 <= x[12] <= np.log10(2e4) + 1e-9): bad.append('MHp')
    if not (2 - 1e-9 <= x[13] <= np.log10(2e4) + 1e-9): bad.append('M33')
    if not (0 <= x[14] <= 0.999 + 1e-9): bad.append('u')
    if np.abs(x[15:19]).max() > SQ4PI*(1 + 1e-9): bad.append('lambda3-6>sqrt(4pi)')
    if np.abs(eta).max() > ETA_MAX*(1 + 1e-9): bad.append('eta>%g' % ETA_MAX)
    return bad


def quartics(sc, eta):
    c = np.zeros(11); c[0], c[2], c[3], c[4], c[5] = sc['lam1'], sc['lam3'], sc['lam4'], sc['lam5'], sc['lam6']
    c[1], c[6:] = eta[0], eta[1:]
    return c


def accept(x, eta, cmin, logL=None, collider=True, n_vac=80, seed=11, stop_early=False, ordering=None, scope='legacy'):
    if scope not in ('legacy','restricted'): raise ValueError('invalid acceptance scope')
    if scope == 'restricted' and logL is not None: raise ValueError('Use wp3_boundary for final RG classification')
    if scope == 'legacy' and cmin is None: raise ValueError('legacy reference required')
    ordering = scan_ordering(ordering)
    x = np.asarray(x, float); eta = np.asarray(eta, float)
    unresolved = []; dom = in_domain(x, eta)
    cuts = {'domain': not dom}
    if dom:
        return dict(status='FAIL', accepted=False, chi2=float('nan'), cuts=cuts, domain_violations=dom, unresolved=unresolved)
    e = H.evaluate(list(x), ordering, eta=eta); sc = e['sc']; o = e['obs']
    cuts.update({'chi2': bool(np.isfinite(e['chi2_acc']) and (cmin is None or e['chi2_acc'] <= cmin + DCHI2)), 'penalty': e['pen'] == 0})   # chi2_acc: measured quantities only (zee/hgmodel.STAT_V2); upper limits are the cuts below
    if H.STAT_V2 and not o.get('lfv_complete'): H.complete_lfv(o, list(x), eta)
    # Higgs LFV cuts use the final model width below, never the fit denominator.
    HARD = {k: v for k, v in H.hard_limits().items() if k not in ('h_tau_mu', 'h_tau_e')}
    if scope == 'restricted':
        # Incomplete LFV rates are recorded separately by the fixed-order evaluator.
        for k in ('mu_e_g','mu_3e','Cr_Au','tau_mu_g','tau_e_g','tau_3mu','tau_mumue'):
            HARD.pop(k,None)
    cuts.update(H.flavour_cuts(o))
    cuts.update({'lim_' + k: bool(o[k] <= lim) for k, lim in HARD.items()})
    # robustness against the H+-W-+ gamma set (transcription not independently verified): all hard limits must also hold with the set
    # switched off and with its overall sign reversed
    hw_ok = True
    for sgn in ((0.0, -1.0) if scope == 'legacy' else ()):
        DF.HW_SCALE = sgn
        try:
            o2 = H.evaluate(list(x), ordering, eta=eta)['obs']
            if H.STAT_V2 and not o2.get('lfv_complete'): H.complete_lfv(o2, list(x), eta)
            hw_ok &= all(o2[k] <= lim for k, lim in HARD.items())
        finally: DF.HW_SCALE = 1.0
    if scope == 'legacy': cuts['hw_variants'] = bool(hw_ok)
    cuts['yukawa_perturbative'] = bool(H.yukawa_max(x, sc) < H.YUK_MAX)
    bpull = FL.bsg_pull(sc); cuts['bsgamma'] = bool(abs(bpull) <= FL.BSG_NSIGMA)
    rec = dict(ordering=ordering, chi2=float(e['chi2_acc']), chi2_guide=float(e['chi2']), classes=H.classify(o), naturalness=e['nat'], chi2_parts=dict(osc=e['chi_osc'], univ=e['chi_univ'], stu=e['chi_stu'], higgs=e['chi_higgs'],
               **{k: float(v) for k, v in e['chi_bounds'].items()}), obs={k: float(v) for k, v in o.items()}, sc=sc, cuts=cuts,
               bsgamma_e4=float(FL.bsg_e4(sc)), unresolved=unresolved, validity='not certified (no cutoff requested)' if logL is None else 'cutoff requested')
    def fin(status_override=None):
        failed = [k for k, v in cuts.items() if not v]
        rec['status'] = 'FAIL' if failed else ('UNRESOLVED' if unresolved else 'PASS')
        rec['accepted'] = rec['status'] == 'PASS'; rec['failed_cuts'] = failed
        rec['chi2_class'] = chi2_class(rec['chi2'], cmin) if cmin is not None else None; rec['dchi2'] = rec['chi2'] - cmin if cmin is not None else None; rec['lfv'] = H.lfv_record(o) if scope == 'legacy' else {'overall':'NOT_ASSESSED_BY_BASELINE'}
        rec['scope'] = scope
        if scope == 'restricted':
            rec['baseline_pass'] = rec['status'] == 'PASS'; rec['accepted'] = False; rec['physical_acceptance'] = None      # V6: nested sensitivity class (not a CL) and the per-limit LFV record
        return rec
    # Drell-Yan screen: needs only the charged-scalar branching ratios (zee/chargedbr.py), so it runs without HiggsTools
    cbr = CB.widths_and_brs(x, eta); br = cbr['BR']
    dyr = DY.decide(cbr['m'], cbr['d'], [b['enu'] for b in br], [b['munu'] for b in br], [b['taunu'] for b in br])
    rec['DY'] = dict(status=dyr['status'], S_fb=dyr['S_fb'], states=dyr['states'], widths=cbr['width'], BR=br)
    if dyr['status'] == 'UNRESOLVED': unresolved.append('DY screen unresolved')
    else: cuts['DY'] = dyr['status'] in ('PASS', 'NOT_TESTED'); rec['DY']['not_tested'] = dyr['status'] == 'NOT_TESTED'     # NOT_TESTED: a state above the recast domain with negligible leptonic BR (no constraint claimed)
    if stop_early and not all(cuts.values()): return fin()
    if collider:
        try:
            import hcoll
        except Exception as ex:
            unresolved.append('collider module unavailable: %s' % type(ex).__name__); hcoll = None
        if hcoll is not None:
            col, _ = hcoll.run(x, eta, ordering=ordering); rec['collider'] = col
            H.apply_higgs_widths(o, col)
            rec['obs'] = {k: float(v) for k, v in o.items()}
            rec['higgs_width_convention'] = 'HiggsTools model total width (final decay table)'
            if os.environ.get('ZEE_HB_RATIO_MAX'):   # scan configuration: demand headroom against a common rate change of the heavy neutral gluon-fusion predictions (ratio 0.8 = 25% headroom)
                cuts['HB_headroom'] = bool(col.get('HB_max_obsRatio_HA', 0.0) <= float(os.environ['ZEE_HB_RATIO_MAX']))
            cuts.update(HB=bool(col['HB_allowed']), HS=bool(col['HS_chi2'] - HSREF <= HS_DCHI2),
                        h_tau_mu=bool(col['BR_h_tau_mu'] <= H_TAU_MU), h_tau_e=bool(col['BR_h_tau_e'] <= H_TAU_E))
    else:
        unresolved.append('collider tests not run (HB/HS/Higgs LFV)')
    if stop_early and not all(cuts.values()): return fin()
    c = quartics(sc, eta)
    if scope == 'legacy':
        t0 = np.log(min(sc['m1'], sc['mA'], sc['mH']))
        Lf, why = L.lam_valid(c, t0, -sc['tb'], status=True); rec.update(Lf=float(Lf), Lf_status=why)
        cuts['rg_start'] = bool(why not in ('nonfinite', 'unitarity@start', 'BFB@start', 'yukawa@start') and c[10] > 0 and L._bfb(c) > 1e-6)
        if logL is not None: cuts['cutoff'] = bool(why not in ('integration', 'nonfinite') and Lf >= logL)
    else:
        from zee import bfb2
        v = float(bfb2.min_vred(c)); u = float(vac.unit_max(c))
        rec['tree_theory'] = dict(bfb=v,unitarity=u,perturbativity=float(np.abs(c).max()))
        cuts['rg_start'] = bool(c[10]>0 and v>1e-6 and u<=8*np.pi and np.abs(c).max()<=4*np.pi)
        rec['validity']='tree boundary only; separate WP3 evolution required'
    g = vac.global_search(c, sc, nstart=n_vac, rng=np.random.default_rng(seed))
    rec['vacuum'] = {k: g[k] for k in ('status', 'n', 'n_conv', 'n_fail', 'deepest', 'V_EW', 'ew_grad')}
    if scope == 'restricted' and g['status'] == 'unresolved': unresolved.append('tree vacuum minimization unresolved')
    else: cuts['vacuum'] = g['status'] == 'ok'
    return fin()
