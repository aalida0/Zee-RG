"""Neutral-scalar interference and spectrum-sensitivity study of mu -> e gamma (V14 P0).  Usage: ZEE_INPUTS=modern2026 python3 gate2/dipole_interference.py > results/corrected/dipole_interference.json
 (1) per-scalar (h,H,A) / per-internal-lepton / internal-vs-external-flip decomposition of the one-loop neutral amplitude of zee.dipfull.amplitudes, reconstructed from the formulas and checked against
     dipfull's own 'n1' part and against the production branching ratio;  C = |A_H,int + A_A,int| / (|A_H,int| + |A_A,int|)  (cancellation fraction of the internal-flip A_R, not a probability).
 (2) fixed-coupling sensitivity: m_A -> m_A + d, m_H -> m_H + d (ILLUSTRATIVE: the neutral spectrum is moved with the couplings held; not a physical theory uncertainty) and Br versus m_H - m_A.
 (3) potential-consistent variations at fixed f, Y2 (so M_nu and the oscillation inputs are unchanged): lambda_5 (splits H and A, moves m_H, m_A oppositely), lambda_4 (moves both), lambda_6 (alignment);
     rates, chi2 and the 13-variant tree-level scale are recomputed for each; the corrected low-energy gate is NOT rerun here (listed 'chi2' vs limit only)."""
import sys, os, json, numpy as np
os.environ.setdefault('ZEE_INPUTS', 'modern2026')   # release default (V14 freeze): RPP-2026 oblique fit, z=1.95996, DESI-DR2; legacy T is OFF unless ZEE_STU_LEGACY_HG=1
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path[:0] = [ROOT, os.path.join(ROOT, 'gate1'), os.path.join(ROOT, 'gate2')]
from zee import hgmodel as H, dipfull as DF
import benchmarks as BMK, cert as CE, accept as AC
PI2 = np.pi**2; J, I = 0, 1    # mu -> e gamma: final e (0), initial mu (1)
ALPHA_NORM = lambda AL, AR: 48 * np.pi**3 * H.ALPHA / H.GF**2 * (abs(AL)**2 + abs(AR)**2)


def inputs(x, eta):
    sc = H.scalar_sector(x); f, Y = H.unpack(x); Lam, Dd = H.lepton_couplings(Y, sc); mass = {'h': H.MH, 'H': sc['mH'], 'A': sc['mA']}; return sc, f, Y, Lam, Dd, mass


def decompose(Lam, mass):
    """A_R, A_L [J,I] of the neutral loop, split into scalar p, internal lepton k and flip type."""
    M = DF.M; out = {}
    for p, L in Lam.items():
        m2 = mass[p]**2; lg = np.log(m2 / M**2) - 1.5; Lc = L.conj(); d = {}
        for k in range(3):
            # internal flip (m_k/m_I) log term
            aR_int = L[J, k] * L[k, I] * DF.MKI[k, I] * lg[k] / (16 * PI2 * m2)
            aL_int = Lc[k, J] * Lc[I, k] * DF.MKI[k, I] * lg[k] / (16 * PI2 * m2)       # (Lc.T @ (Lc.T*W))[J,I] = sum_k Lc[k,J] Lc[I,k] W[k,I]
            e2 = L[J, k] * Lc[I, k]; e1 = Lc[k, J] * L[k, I]
            aR_ext = (e2 + DF.MJI[J, I] * e1) / 6 / (16 * PI2 * m2); aL_ext = (e1 + DF.MJI[J, I] * e2) / 6 / (16 * PI2 * m2)
            d[k] = dict(AR_int=aR_int, AL_int=aL_int, AR_ext=aR_ext, AL_ext=aL_ext)
        out[p] = d
    return out


def tot(dec, key, scal=None):
    return sum(dec[p][k][key] for p in (scal or dec) for k in range(3))


def br(AL, AR): return float(ALPHA_NORM(AL, AR))


def rates(x, eta):
    e = H.evaluate(list(x), 'NO', eta=np.array(eta)); return e


def tree_scale(x, eta):
    """13-variant tree-level reach with COMPLETENESS (V15): `min_complete` is the minimum over the 13 variants only if all 13 are eligible (defined, physical stop), else None;
    `min_eligible_only` is the minimum over the eligible variants (NOT a 13/13 minimum, shown for information); statuses and counts are recorded."""
    st = {}; sc = []
    for p in CE.FULL:
        r = BMK.piece(np.array(x), np.array(eta), p); s_ = CE.variant_status(None if r.get('fail') is None else str(r['fail'])); st[p] = s_
        if CE.eligible(s_): sc.append(float(r['log10Lambda']))
    return dict(n_expected=len(CE.FULL), n_eligible=len(sc), complete=len(sc) == len(CE.FULL), min_complete=(min(sc) if len(sc) == len(CE.FULL) else None), min_eligible_only=(min(sc) if sc else None), statuses={k: str(v) for k, v in st.items()})


def lambda5_window(x, eta, cmin, br_nom, thresholds=(6e-14, 1.5e-13), grid=np.linspace(-0.5, 0.5, 201)):
    """Window of delta(lambda5) around the benchmark (fixed f, Y2, all other parameters) in which the one-loop Br(mu->e gamma) stays >= each threshold and chi2 <= cmin+3.84; endpoints are the sign changes of
    (Br - threshold) and (chi2 - limit) on a grid of 201 points, refined by Brent root finding (xtol 1e-6) -- a LOCAL slice and a chi^2 condition, not a globally allowed interval."""
    from scipy.optimize import brentq
    idx = 16; lim = cmin + 3.84
    def ev(d):
        x2 = np.array(x, float).copy(); x2[idx] += d; e = rates(x2, eta); return float(e['obs']['mu_e_g']), float(e['chi2'])
    vals = {}
    def f(d):
        k = round(float(d), 12)
        if k not in vals: vals[k] = ev(d)
        return vals[k]
    out = dict(method='grid of %d points in [%.2f, %.2f] + Brent refinement (xtol 1e-6)' % (len(grid), grid[0], grid[-1]), chi2_limit=lim)
    def roots(fun):
        r = []; g = [fun(d) for d in grid]
        for i in range(len(grid) - 1):
            if g[i] == 0: r.append(float(grid[i]))
            elif g[i] * g[i + 1] < 0: r.append(float(brentq(fun, grid[i], grid[i + 1], xtol=1e-6)))
        return r
    out['chi2_crossings'] = roots(lambda d: f(d)[1] - lim)
    for t in thresholds: out['br_crossings_%g' % t] = roots(lambda d, t=t: f(d)[0] - t)
    # connected interval containing delta = 0 on which chi2 <= limit and Br >= threshold
    def interval(t):
        okf = lambda d: f(d)[1] <= lim and f(d)[0] >= t
        if not okf(0.0): return None
        cr = sorted(out['chi2_crossings'] + out['br_crossings_%g' % t]); lo = max([c for c in cr if c < 0], default=None); hi = min([c for c in cr if c > 0], default=None)
        return dict(lo=lo, hi=hi, open_lo=lo is None, open_hi=hi is None)
    out['window_chi2_and_br'] = {('%g' % t): interval(t) for t in thresholds}
    out['window_chi2_only'] = dict(lo=max([c for c in out['chi2_crossings'] if c < 0], default=None), hi=min([c for c in out['chi2_crossings'] if c > 0], default=None))
    return out


def study(name, rec, cmin):
    x = np.array(rec['x'], float); eta = np.array(rec['eta'], float); sc, f, Y, Lam, Dd, mass = inputs(x, eta)
    dec = decompose(Lam, mass); AL_all, AR_all, P = DF.amplitudes(Lam, mass, f, Dd, sc, DF.charged_trilinears(sc, eta[1], eta[2], eta[4]), parts=True)
    ARn, ALn = P['n1'][1][J, I], P['n1'][0][J, I]
    res = dict(name=name, recon_AR_rel_err=abs(tot(dec, 'AR_int') + tot(dec, 'AR_ext') - ARn) / abs(ARn), recon_AL_rel_err=abs(tot(dec, 'AL_int') + tot(dec, 'AL_ext') - ALn) / abs(ALn))
    ev = rates(x, eta); res['br_production'] = float(ev['obs']['mu_e_g']); res['br_from_total'] = br(AL_all[J, I], AR_all[J, I])
    res['A_R_total'] = [AR_all[J, I].real, AR_all[J, I].imag]; res['A_L_total'] = [AL_all[J, I].real, AL_all[J, I].imag]; res['A_R_neutral'] = [ARn.real, ARn.imag]
    comp = {}
    for p in dec:
        comp[p] = {k: {t: [dec[p][k][t].real, dec[p][k][t].imag] for t in dec[p][k]} for k in dec[p]}
        comp[p]['sum'] = {t: [sum(dec[p][k][t] for k in range(3)).real, sum(dec[p][k][t] for k in range(3)).imag] for t in ('AR_int', 'AL_int', 'AR_ext', 'AL_ext')}
    res['components'] = comp
    aH = sum(dec['H'][k]['AR_int'] for k in range(3)); aA = sum(dec['A'][k]['AR_int'] for k in range(3)); ah = sum(dec['h'][k]['AR_int'] for k in range(3))
    res['C_internal_HA'] = float(abs(aH + aA) / (abs(aH) + abs(aA))); res['abs_AR_int'] = dict(H=float(abs(aH)), A=float(abs(aA)), h=float(abs(ah)))
    ext = sum(tot(dec, 'AR_ext', [p]) for p in dec)
    res['AR_int_HA_sum'] = [(aH + aA).real, (aH + aA).imag]; res['AR_int_h'] = [ah.real, ah.imag]; res['AR_ext_all'] = [ext.real, ext.imag]
    res['tau_loop_fraction_of_int'] = float(abs(sum(dec[p][2]['AR_int'] for p in ('H', 'A', 'h'))) / abs(sum(dec[p][k]['AR_int'] for p in ('H', 'A', 'h') for k in range(3))))
    res['interference_2ReAHAA'] = float(2 * (aH * np.conj(aA)).real); res['AR_int_abs_sq_H_plus_A'] = float(abs(aH)**2 + abs(aA)**2)
    # (2) fixed-coupling shifts of the neutral masses (illustrative)
    BR0 = res['br_production']; sh = {}
    for which in ('A', 'H'):
        row = {}
        for dm in (-5, -2, -1, 0, 1, 2, 5):
            m2 = dict(mass); m2[which] = mass[which] + dm; a_l, a_r = DF.amplitudes(Lam, m2, f, Dd, sc, DF.charged_trilinears(sc, eta[1], eta[2], eta[4])); row[str(dm)] = br(a_l[J, I], a_r[J, I]) / BR0
        sh[which] = row
    res['fixed_coupling_mass_shift_ratio'] = sh
    curve = []
    for dm in np.linspace(-60, 60, 61):
        m2 = dict(mass); m2['A'] = mass['A'] + dm; a_l, a_r = DF.amplitudes(Lam, m2, f, Dd, sc, DF.charged_trilinears(sc, eta[1], eta[2], eta[4])); curve.append((mass['H'] - m2['A'], br(a_l[J, I], a_r[J, I])))
    res['curve_mH_minus_mA_vs_br'] = curve; res['mH_minus_mA_input'] = mass['H'] - mass['A']; res['masses'] = {k: float(v) for k, v in mass.items()}
    # largest |dm_A| (couplings fixed) before Br falls below the MEG II design 6e-14, if it does
    below = [(d, v) for d, v in ((c[0] - (mass['H'] - mass['A']), c[1]) for c in curve)]
    # (3) potential-consistent variations
    pv = []
    for lab, idx, deltas in (('lambda5', 16, (-0.48, -0.24, -0.1, -0.05, 0.05, 0.1, 0.24)), ('lambda4', 18, (-0.2, -0.1, -0.05, 0.05, 0.1, 0.2)), ('lambda6', 17, (-0.04, -0.02, -0.01, 0.01, 0.02, 0.04))):
        for d in deltas:
            x2 = x.copy(); x2[idx] += d
            try:
                e2 = rates(x2, eta); s2 = H.scalar_sector(x2)
                pv.append(dict(par=lab, delta=d, lam=float(x2[idx]), mH=float(s2['mH']), mA=float(s2['mA']), cba=float(s2['cba']), br=float(e2['obs']['mu_e_g']), ratio=float(e2['obs']['mu_e_g']) / BR0, chi2=float(e2['chi2']), pen=float(np.sum(e2['pen'])) if np.ndim(e2['pen']) else float(e2['pen']),
                               tau_mu_g=float(e2['obs']['tau_mu_g']), h_tau_mu=float(e2['obs'].get('h_tau_mu', 0.0))))
            except Exception as ex: pv.append(dict(par=lab, delta=d, error=str(ex)))
    lim = cmin + 3.84
    # full gate rerun (acceptance gate incl. HiggsTools + vacuum, and the 13-variant tree-level RG scale) for the variations that stay inside the chi^2 limit:
    # the two extreme BR ratios and the largest |delta lambda5| among them (<= 3 per benchmark; each costs several minutes)
    ok = [q for q in pv if 'chi2' in q and q['chi2'] <= lim and np.isfinite(q['ratio'])]
    sel = []
    if ok:
        for q in (min(ok, key=lambda q: q['ratio']), max(ok, key=lambda q: q['ratio']), max([q for q in ok if q['par'] == 'lambda5'] or ok, key=lambda q: abs(q['delta']))):
            if q not in sel: sel.append(q)
    for q in sel:
        x2 = x.copy(); x2[{'lambda5': 16, 'lambda4': 18, 'lambda6': 17}[q['par']]] += 0.0; x2[{'lambda5': 16, 'lambda4': 18, 'lambda6': 17}[q['par']]] = q['lam']
        try:
            a = AC.accept(x2, np.array(eta), cmin, n_vac=40); hb = (a.get('collider') or {})
            q['gate'] = dict(status=a['status'], failed_cuts=a.get('failed_cuts'), unresolved=a['unresolved'], chi2=a['chi2'], tree_scale=tree_scale(x2, eta), HB_allowed=hb.get('HB_allowed'),
                             HB_obsRatio=(max(v['obsRatio'] for v in hb['HB_limits'].values()) if isinstance(hb.get('HB_limits'), dict) and hb['HB_limits'] else None), DY=(a.get('DY') or {}).get('status'))
        except Exception as ex: q['gate'] = dict(error=str(ex))
    res['potential_consistent'] = pv; res['chi2_limit'] = lim
    res['lambda5_window'] = lambda5_window(x, eta, cmin, BR0)
    return res


if __name__ == '__main__':
    # explicit inputs (V16): DI_BENCH = benchmark records (default: frozen results/corrected/benchmarks_corrected.json), DI_CMIN_FILE = reference minimum (default: frozen results/refit_reference_corrected.json); their sha256 are recorded
    import hashlib
    bf = os.path.abspath(os.environ.get('DI_BENCH', os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json'))); cf = os.path.abspath(os.environ.get('DI_CMIN_FILE', os.path.join(ROOT, 'results', 'refit_reference_corrected.json')))
    B = json.load(open(bf)); cmin = json.load(open(cf))['best']['chi2']
    names = sys.argv[1:] or ['BM1', 'BM2', 'BP1', 'BP3c']
    out = {n: study(n, B[n], cmin) for n in names}
    out['__meta__'] = dict(bench_file=bf, bench_sha256=hashlib.sha256(open(bf, 'rb').read()).hexdigest(), cmin_file=cf, cmin_sha256=hashlib.sha256(open(cf, 'rb').read()).hexdigest(), chi2_ref=cmin, zee_inputs=os.environ.get('ZEE_INPUTS'))
    print(json.dumps(BMK.clean(out), indent=1))
