"""Full low-energy acceptance, including collider, vacuum and RG boundary checks."""
import os
import sys, numpy as np
_R = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _R); sys.path.insert(0, _R + '/gate2')
from zee import hgmodel as H, vac, flavour as FL, chargedbr as CB, dy as DY, dipfull as DF
import coarse_rg as L
from scan_order import ordering as scan_ordering

HSREF = 152.05  # SM-like chi2 at 125.13 GeV with the pinned HiggsSignals dataset
DCHI2 = 10.0
HS_DCHI2 = 3.84
DCHI2_GEN = DCHI2                  # V6 P0.6: generation window of chi2_acc above the reference; nested classes below are SENSITIVITY classes (not confidence levels), assigned after final validation
DCHI2_NESTED = (3.84, 6.0, 10.0)


def chi2_class(chi2, cmin):
    """tightest nested class of Delta chi2 = chi2 - cmin: 'D3.84', 'D6', 'D10' or None (outside the generation window)"""
    d = chi2 - cmin
    for lim, nm in ((3.84, 'D3.84'), (6.0, 'D6'), (10.0, 'D10')):
        if d <= lim: return nm
    return None


H_TAU_E = H.BOUNDS["h_tau_e"][0]; H_TAU_MU = H.H_TAU_MU_LIMIT
# HiggsSignals reference: the SM-like value of the same dataset and tool (159 observables; 153.72 at 125.5 GeV, 152.05 at the PDG 2026 mass 125.13 GeV); a point passes if it is not worse than the SM-like value by more than 3.84
SQ4PI = np.sqrt(4*np.pi)
FMAX = 0.1                                   # |f|, |Y2| components (declared domain of the paper)
ETA_MAX = 3.0                                # |free quartics|


S0 = 1e-6
ZM = np.arcsinh(FMAX / S0)


def tx(z):
    return np.concatenate([S0 * np.sinh(z[:11]), z[11:19]])


def tz(x):
    box = np.clip(np.asarray(x[:11], float), -FMAX, FMAX)
    return np.concatenate([np.arcsinh(box / S0), np.asarray(x[11:19], float)])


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


def passes_hw_variants(x, eta, ordering, limits):
    """Apply the same limits with the charged Higgs–W–photon amplitude off and reversed."""
    for sign in (0.0, -1.0):
        DF.HW_SCALE = sign
        try:
            obs = H.evaluate(list(x), ordering, eta=eta)['obs']
            if not obs.get('lfv_complete'):
                H.complete_lfv(obs, list(x), eta)
            if not all(obs[k] <= lim for k, lim in limits.items()):
                return False
        finally:
            DF.HW_SCALE = 1.0
    return True


def dy_screen(x, eta):
    decays = CB.widths_and_brs(x, eta)
    br = decays['BR']
    result = DY.decide(decays['m'], decays['d'], [b['enu'] for b in br],
                       [b['munu'] for b in br], [b['taunu'] for b in br])
    return result, decays


def collider_cuts(col):
    cuts = dict(HB=bool(col['HB_allowed']), HS=bool(col['HS_chi2'] - HSREF <= HS_DCHI2),
                h_tau_mu=bool(col['BR_h_tau_mu'] <= H_TAU_MU), h_tau_e=bool(col['BR_h_tau_e'] <= H_TAU_E))
    headroom = os.environ.get('ZEE_HB_RATIO_MAX')
    if headroom:
        cuts['HB_headroom'] = bool(col.get('HB_max_obsRatio_HA', 0.0) <= float(headroom))
    return cuts


def rg_screen(c, sc):
    t0 = np.log(min(sc['m1'], sc['mA'], sc['mH']))
    reach, reason = L.lam_valid(c, t0, -sc['tb'], status=True)
    boundary_ok = (reason not in ('nonfinite', 'unitarity@start', 'BFB@start', 'yukawa@start')
                   and c[10] > 0 and L._bfb(c) > L.BFB_TOL)
    return float(reach), reason, bool(boundary_ok)


def accept(x, eta, cmin, logL=None, collider=True, n_vac=80, seed=11, stop_early=False, ordering=None):
    ordering = scan_ordering(ordering)
    x = np.asarray(x, float); eta = np.asarray(eta, float)
    unresolved = []; dom = in_domain(x, eta)
    cuts = {'domain': not dom}
    if dom:
        return dict(status='FAIL', accepted=False, chi2=float('nan'), cuts=cuts, domain_violations=dom, unresolved=unresolved)
    e = H.evaluate(list(x), ordering, eta=eta); sc = e['sc']; o = e['obs']
    cuts.update({'chi2': bool(np.isfinite(e['chi2_acc']) and e['chi2_acc'] <= cmin + DCHI2), 'penalty': e['pen'] == 0})   # chi2_acc contains measured quantities; upper limits are separate cuts
    if not o.get('lfv_complete'): H.complete_lfv(o, list(x), eta)
    HARD = H.hard_limits()
    cuts.update(H.flavour_cuts(o))
    cuts.update({'lim_' + k: bool(o[k] <= lim) for k, lim in HARD.items()})
    cuts['hw_variants'] = passes_hw_variants(x, eta, ordering, HARD)
    cuts['yukawa_perturbative'] = bool(H.yukawa_max(x, sc) < H.YUK_MAX)
    bpull = FL.bsg_pull(sc); cuts['bsgamma'] = bool(abs(bpull) <= FL.BSG_NSIGMA)
    rec = dict(ordering=ordering, chi2=float(e['chi2_acc']), chi2_guide=float(e['chi2']), classes=H.classify(o), naturalness=e['nat'], chi2_parts=dict(osc=e['chi_osc'], univ=e['chi_univ'], stu=e['chi_stu'], higgs=e['chi_higgs'],
               **{k: float(v) for k, v in e['chi_bounds'].items()}), obs={k: float(v) for k, v in o.items()}, sc=sc, cuts=cuts,
               bsgamma_e4=float(FL.bsg_e4(sc)), unresolved=unresolved, validity='not certified (no cutoff requested)' if logL is None else 'cutoff requested')
    def fin():
        failed = [k for k, v in cuts.items() if not v]
        rec['status'] = 'FAIL' if failed else ('UNRESOLVED' if unresolved else 'PASS')
        rec['accepted'] = rec['status'] == 'PASS'; rec['failed_cuts'] = failed
        rec['chi2_class'] = chi2_class(rec['chi2'], cmin); rec['dchi2'] = rec['chi2'] - cmin; rec['lfv'] = H.lfv_record(o)      # V6: nested sensitivity class (not a CL) and the per-limit LFV record
        return rec
    dyr, cbr = dy_screen(x, eta)
    br = cbr['BR']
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
            cuts.update(collider_cuts(col))
    else:
        unresolved.append('collider tests not run (HB/HS/Higgs LFV)')
    if stop_early and not all(cuts.values()): return fin()
    c = quartics(sc, eta)
    Lf, why, cuts['rg_start'] = rg_screen(c, sc)
    rec.update(Lf=Lf, Lf_status=why)
    if logL is not None: cuts['cutoff'] = bool(why not in ('integration', 'nonfinite') and Lf >= logL)
    g = vac.global_search(c, sc, nstart=n_vac, rng=np.random.default_rng(seed))
    rec['vacuum'] = {k: g[k] for k in ('status', 'n', 'n_conv', 'n_fail', 'deepest', 'V_EW', 'ew_grad')}
    cuts['vacuum'] = g['status'] == 'ok'
    return fin()
