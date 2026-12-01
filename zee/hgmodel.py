"""Restricted Zee texture with 19 spectrum/Yukawa coordinates and six spectator quartics."""
import numpy as np

from . import V_EW as V
from . import neutrino as N, scalars as S, observables as O, stu as T, bz as B, dipfull as DF
from .observables import M_LEP, GF, ALPHA, BR_TAU_LNUNU

from . import M_HIGGS as MH
ME_, MMU, MTAU = M_LEP
SQ4PI = np.sqrt(4 * np.pi)
import os as _os
from . import EXPERIMENT, nufit as _nf
TB_MAX = float(np.sqrt(4*np.pi) * V / (np.sqrt(2)*172.5))
NAMES = ["f_et", "f_mt", "Y_et", "Y_tt_re", "Y_tt_im", "Y_tm_re", "Y_tm_im", "Y_te_re", "Y_te_im",
         "Y_mt_re", "Y_mt_im", "ln_tb", "lMHp", "lM33", "u", "lam3", "lam5", "lam6"]
LO = np.array([-.1, -.1, -.1] + [-.1] * 8 + [np.log(.3), 2.0, 2.0, 0.0, -SQ4PI, -SQ4PI, -SQ4PI])
HI = np.array([.1, .1, .1] + [.1] * 8 + [np.log(TB_MAX), 4.3, 4.3, 0.999, SQ4PI, SQ4PI, SQ4PI])

STU_HG_LEGACY = False
STU_C, STU_S = T.STU_CENTRAL, T.STU_SIGMA
STU_COV = np.array([[1, T.RHO["ST"], T.RHO["SU"]], [T.RHO["ST"], 1, T.RHO["TU"]], [T.RHO["SU"], T.RHO["TU"], 1]]) * np.outer(STU_S, STU_S)
UNIV = EXPERIMENT["universality"]
UNIV_KEYS = ("tm", "te")
rho = EXPERIMENT["univ_corr_tm_te"]
UNIV_CORR = np.array([[1, rho], [rho, 1]])
HIGGS = {"gg": (1.14, .185), "ZZ": (1.29, .245), "WW": (1.09, .17), "tt": (1.11, .23), "bb": (0.70, .28)}
BR_SM = dict(bb=.5809, WW=.2152, gg=.0818, tt=.0627, cc=.0289, ZZ=.0264, gg_=.00227, Zg=.00154)
BOUNDS = {k: tuple(v) for k, v in EXPERIMENT["bounds"].items()}
H_TAU_MU_LIMIT = BOUNDS["h_tau_mu"][0]
GEN_SUMM = EXPERIMENT["generation_sum_m_eV"]
SUMM_CLASSES = tuple(EXPERIMENT["sum_m_classes_eV"])
AMU, AMU_SIGMA = EXPERIMENT["delta_a_mu"]
CLASSIFY = ("sum_m", "m_ee")
KAPPA, KAPPA3 = 1.0, 0.25
LFV_FULL = STAT_V2 = True
ING = set("osc lfv cr cosmo amu univ".split())
_NF = {}


def hard_limits():
    """observable -> upper limit imposed as a hard cut (classified observables excluded; the cosmological sum at its loose generation limit)"""
    d = {k: v[0] for k, v in BOUNDS.items() if k not in CLASSIFY}
    if "sum_m" in CLASSIFY: d["sum_m"] = GEN_SUMM
    return d


M_EE_CLASS = EXPERIMENT["m_ee_class_eV"]   # eV: upper end of the KamLAND-Zen 800 range 28-122 meV (arXiv:2406.11438); classification only (nuclear-matrix-element dependent); BOUNDS['m_ee'] is the older value used only by the smooth guide surrogate
FLAVOUR_CUTS = True   # V6: the Delta m_Bs and B->tau nu windows are requirements (hard cuts), not classes


def window_limits():
    """two-sided analytic windows imposed as hard cuts: observable -> (low, high).  Delta m_Bs/SM in [0.897, 1.110] (2 sigma of the stated asymmetric SM uncertainty, not a calibrated combined CL);
    B -> tau nu / SM in the frozen 2 sigma rule of zee/btaunu_rule.py (measured vs the SM envelope over V_ub and f_B)"""
    from . import bmixing as _BM, btaunu_rule as _BR
    return {"dF2_ratio": (_BM.R_MIN, _BM.R_MAX), "Btaunu_ratio": (_BR.R_MIN, _BR.R_MAX)} if FLAVOUR_CUTS else {}


def window_ok(ob):
    """{name: bool}; NaN fails"""
    return {k: bool(lo <= ob[k] <= hi) for k, (lo, hi) in window_limits().items() if k in ob}
def flavour_cuts(ob):
    """The same two flavour windows in the reference and both acceptance gates."""
    from . import bmixing as BM, btaunu_rule as BR
    return {"Bs_mixing": BM.dF2_ok(ob["dF2_ratio"]), "Btaunu": BR.btaunu_ok(ob["Btaunu_ratio"])} if STAT_V2 else {}


def classify(ob):
    """classification flags of a point (not cuts): cosmology and 0nubb"""
    c = {"sum_m_le_%g" % s: bool(ob["sum_m"] <= s) for s in SUMM_CLASSES}
    c["m_ee_le_limit"] = bool(ob["m_ee"] <= M_EE_CLASS)
    if STAT_V2 and "dF2_ratio" in ob:
        c["bsg_linear_ok"] = bool(ob.get("bsg_linear_ok", True))   # linearised B->X_s gamma formula controlled (|DC7|,|DC8| <= 0.1); the cut is still applied, the class flags uncontrolled LO
        from . import btaunu_rule as _BR
        c["btaunu_ok"] = _BR.btaunu_ok(ob.get("Btaunu_ratio", 1.0))   # frozen 2 sigma rule: measured (1.09+-0.24)e-4 vs the SM envelope over V_ub in [3.42, 4.06]e-3 and f_B = 190.0+-1.3 MeV; not a chi2 term
        from . import bmixing as _BM
        c["dF2_ok"] = _BM.dF2_ok(ob["dF2_ratio"])   # frozen 2 sigma window [0.897, 1.110] on Delta m_Bs/SM (exp 17.765 vs SM 18.4 +0.7 -1.2 ps^-1); computed for every point, any mass
    if STAT_V2 and not ob.get("lfv_complete") and "Cr_Au_hi" in ob: c["conversion_robust"] = bool(ob["Cr_Au_hi"] <= BOUNDS["Cr_Au"][0])
    return c


def unpack(x):
    f = np.zeros((3, 3), complex); f[0, 2], f[1, 2] = x[0], x[1]; f -= f.T
    Y = np.zeros((3, 3), complex)
    Y[0, 2] = x[2]; Y[2, 2] = x[3] + 1j * x[4]; Y[2, 1] = x[5] + 1j * x[6]
    Y[2, 0] = x[7] + 1j * x[8]; Y[1, 2] = x[9] + 1j * x[10]
    if len(x) > 19:  # relaxed texture: f_emu, Y2^{ee}, Y2^{emu}, Y2^{mue}, Y2^{mumu} (complex)
        f[0, 1] = x[19]; f[1, 0] = -x[19]
        Y[0, 0] = x[20] + 1j * x[21]; Y[0, 1] = x[22] + 1j * x[23]; Y[1, 0] = x[24] + 1j * x[25]; Y[1, 1] = x[26] + 1j * x[27]
    return f, Y


def rescale_fixed_nu(x, tbv):
    """Carry a point to tan(beta)=tbv with the leading neutrino mass matrix unchanged (scalar masses and mixing fixed): M_nu depends on
    f*tan(beta) and Y2/sin(beta) only (Eq. mnu_hg_leading), so f -> f tb0/tb (indices 0,1 = the two singlet couplings) and
    Y2 -> Y2 sin(beta)/sin(beta0) (indices 2..10 = the doublet couplings, real and imaginary parts); ln tan(beta) is index 11."""
    x1 = np.array(x, float); tb0 = np.exp(x1[11]); sb = lambda t: t / np.sqrt(1 + t * t)
    x1[:2] *= tb0 / tbv; x1[2:11] *= sb(tbv) / sb(tb0); x1[11] = np.log(tbv)
    return x1


def scalar_sector(x):
    """Return dict or None if unphysical; plus 'pen' (hinge sum for stability/perturbativity/>100 GeV)."""
    tb = np.exp(x[11]); MHp = 10 ** x[12]; M33 = 10 ** x[13]
    mu = x[14] * np.sqrt(2) * MHp * M33 / V
    lam3, lam5, lam6 = x[15], x[16], x[17]
    lam4 = x[18] if len(x) > 18 else 0.0   # off-slice: lambda4 free (default 0 = HG slice)
    m1sq, m2sq, phi = S.charged_spectrum(MHp**2, M33**2, mu)
    mA2 = MHp**2 + 0.5 * V**2 * (lam4 - lam5)
    M22 = mA2 + lam5 * V**2; M12 = lam6 * V**2
    d = M22 - MH**2
    degenerate = d < 1e-3 * V**2           # 125.5 GeV must be the LIGHTER CP-even eigenvalue (M22 > m_h^2) and not degenerate with M22;
    if degenerate:                         # otherwise the algebraic root below is not the physical state: the point is penalised
        d = 1e-3 * V**2
    M11 = MH**2 + M12**2 / d
    lam1 = M11 / V**2
    mH2 = M11 + M22 - MH**2
    r = -M12 / d
    sba = 1 / np.sqrt(1 + r**2); cba = r * sba
    lam2 = SQ4PI
    pen = 1.0 if degenerate else 0.0
    hinge = lambda v: max(0.0, v)
    masses = np.sqrt(np.array([max(m1sq, 1e-6), max(m2sq, 1e-6), max(mA2, 1e-6), max(mH2, 1e-6)]))
    pen += sum(hinge(100.0 - m) / 100.0 for m in masses)
    pen += hinge(-lam1) + hinge(lam1 - SQ4PI) + hinge(abs(lam3) - SQ4PI) + hinge(abs(lam5) - SQ4PI) + hinge(abs(lam4) - SQ4PI)
    sq = np.sqrt(max(lam1, 0) * lam2)
    pen += hinge(-(lam3 + sq)) + hinge(-(lam3 + min(lam4, 0.0) - abs(lam5) + sq)) + hinge(2 * abs(lam6) - ((lam1 + lam2) / 2 + lam3 + lam5))
    mu2sq = MHp**2 - 0.5 * V**2 * lam3
    pen += hinge(-mu2sq) / V**2
    return dict(tb=tb, mu=mu, m1=masses[0], m2=masses[1], mA=masses[2], mH=masses[3], phi=phi, sba=sba, cba=cba,
                lam1=lam1, lam6=lam6, lam3=lam3, lam4=lam4, lam5=lam5, MHp=MHp, M33=M33, pen=pen)


def yukawa_max(x, sc):
    """Largest Yukawa-type coupling that must stay perturbative (|y| < sqrt(4 pi) ~ 3.54): lepton couplings of the neutral scalars |Dd_ij|,
    the Zee couplings |f_ij| (charged-scalar coupling 2f) and the top coupling tan(beta) sqrt(2) m_t / v of H+."""
    f, Y = unpack(x); Dd = lepton_couplings(Y, sc)[1]
    return float(max(np.linalg.norm(Dd, 2), 2*np.linalg.norm(f, 2), np.sqrt(2)*sc['tb']*172.5/V))
YUK_MAX = float(np.sqrt(4*np.pi))


def lepton_couplings(Y, sc):
    tb, sba, cba = sc["tb"], sc["sba"], sc["cba"]
    cb = 1 / np.sqrt(1 + tb**2)
    mv = np.diag(M_LEP) / V
    Dd = -np.sqrt(2) * tb * mv + Y.conj().T / cb
    return {"h": sba * mv + cba * Dd / np.sqrt(2), "H": cba * mv - sba * Dd / np.sqrt(2), "A": 1j * Dd / np.sqrt(2)}, Dd


MB_MESON = 5.2793


def btaunu_ratio(Dd, sc, f=None, mB=MB_MESON):
    """Br(B -> tau nu)/SM with the charged scalars of the Zee model (V5 P0.2).  The quark vertex comes from the doublet component U_kD of h_k+
    (U_1D = c, U_2D = -s), with the type-I-like strength tb.  Two lepton vertices exist:
      doublet:  -L = nubar_j Dd_{j l} l_R h+,   Dd = -sqrt2 tb m/v + Y2^dag/cb    (same final state as the SM, antineutrino right-handed: interferes),
                amplitude into nu_j:  delta_{j tau} + kappa_D Dd_{j tau} v/(sqrt2 m_tau),  kappa_D = mB^2 tb sum_k U_kD^2/M_k^2
      singlet:  -L = (2f)_{j l} nu_j^T C l_L h+  (coupling y = 2f, same width normalisation as Dd in charged_lepton_widths): the final state is tau- nu
                (lepton number violated, neutrino of the other helicity), which cannot interfere with the SM or the doublet amplitude; it needs the
                doublet-singlet mixing of the charged states, kappa_S = mB^2 tb sum_k U_kD U_kS/M_k^2 = mB^2 tb c s (1/M_1^2 - 1/M_2^2),
                incoherent contribution  |kappa_S y_{j tau} v/(sqrt2 m_tau)|^2 per neutrino j.
    Limits: Y2 = 0 and one state gives (1 - mB^2 tb^2/M^2)^2.  Final neutrinos (weak basis) are summed incoherently.  f = None switches the singlet part off."""
    c, s = np.cos(sc["phi"]), np.sin(sc["phi"]); kap = mB**2 * sc["tb"] * (c * c / sc["m1"]**2 + s * s / sc["m2"]**2)
    col = np.asarray(Dd)[:, 2] * V / (np.sqrt(2) * M_LEP[2]); amp = kap * col; amp = amp + np.array([0, 0, 1.0])
    r = float(np.sum(abs(amp) ** 2))
    if f is not None:
        kS = mB**2 * sc["tb"] * c * s * (1 / sc["m1"]**2 - 1 / sc["m2"]**2)
        y = 2 * np.asarray(f)[:, 2]
        r += float(np.sum(abs(kS * y * V / (np.sqrt(2) * M_LEP[2])) ** 2))
    return r


def charged_lepton_widths(f, Dd, sc):
    """Gamma(h_k+ -> l_j nu) summed over neutrinos, k = 1, 2 (rows), j = e, mu, tau (columns).
    -L = nubar U^dag Dd e_R (c h1+ - s h2+) + nu^T C (2f) e_L (s h1+ + c h2+)  (HG 3.26-3.27; hep-ph/0604012):
    the width into l_j is the column-j norm of Dd (doublet part) and of 2f (singlet part)."""
    c, s = np.cos(sc["phi"]), np.sin(sc["phi"]); y = 2 * f
    nD = np.sum(abs(Dd) ** 2, axis=0); nf = np.sum(abs(y) ** 2, axis=0)
    return np.array([sc["m1"] / (16 * np.pi) * (c * c * nD + s * s * nf), sc["m2"] / (16 * np.pi) * (s * s * nD + c * c * nf)])


def univ_resid(uni):
    """whitened universality residuals (independent pulls if no correlation is set, else L^-1 (x - mu) with the HFLAV covariance)"""
    d = np.array([(uni[k] - UNIV[k][0]) / UNIV[k][1] for k in UNIV_KEYS])
    return d if UNIV_CORR is None else np.linalg.solve(np.linalg.cholesky(UNIV_CORR), d)


def universality(f, sc, Dd=None):
    """amplitude ratios g_tau/g_mu, g_tau/g_e, g_mu/g_e and the G_F shift from h1+, h2+ exchange, from the complete rates of l_j -> l_i nu nubar with finite lepton masses
    (zee/univ_full.py): singlet (f) and doublet (D) exchange and their mixed exchange, the interference of the scalar operator with V-A in the common neutrino channel
    (helicity-suppressed, Michel eta term), the non-interfering squares, and the lepton-number-violating mixed channel.  Dd = None: doublet part off."""
    from . import univ_full as UF
    D = np.zeros((3, 3), complex) if Dd is None else Dd
    R = UF.universality_full(f, D, sc); g = {k: np.sqrt(v) for k, v in R.items()}
    return {"tm": g["te"] / g["me"], "te": g["tm"] / g["me"], "me": g["tm"] / g["te"]}, g["me"] - 1


def dipoles(i, j, Lam, mass, bz_c):
    """LEGACY (HG eq. 3.13-3.19 leading terms): kept only as a regression approximation; production uses zee.dipfull."""
    """(C_L, C_R) for decay j -> i, HG normalisation (|C|^2 form of eq. 3.12). One-loop neutral (tau inside) + BZ."""
    mj = M_LEP[j]
    cl = cr = 0j
    for p, L in Lam.items():
        m2 = mass[p] ** 2
        lg = np.log(m2 / MTAU**2) - 1.5
        Ld = L.conj().T
        cr += (MTAU / mj) * L[i, 2] * L[2, j] / m2 * lg
        cl += (MTAU / mj) * Ld[i, 2] * Ld[2, j] / m2 * lg
        if j == 2:
            cl += (1.0 / 6.0) * Ld[i, 2] * L[2, j] / m2
    cl, cr = cl / (16 * np.pi**2), cr / (16 * np.pi**2)
    cr += 2 * bz_c[i, j] / mj
    cl += 2 * np.conj(bz_c[j, i]) / mj
    return cl, cr


def charged_c(i, j, f, Dd, sc):
    s2, c2 = np.sin(sc["phi"]) ** 2, np.cos(sc["phi"]) ** 2
    m1, m2 = sc["m1"], sc["m2"]
    Kf = s2 / m1**2 + c2 / m2**2; KH = c2 / m1**2 + s2 / m2**2
    y = 2 * f
    Sf = np.sum(np.conj(y[:, i]) * y[:, j])
    D = Dd.conj().T
    SH = (D @ D.conj().T)[i, j]
    k = -1 / (192 * np.pi**2)
    return k * KH * SH, k * Kf * Sf


def bz_matrix(Lam, mass, sc):
    tb, sba, cba = sc["tb"], sc["sba"], sc["cba"]
    kh = sba - tb * cba; kH = cba + tb * sba
    out = {}
    def top(mf, sgn, nq2):
        return (mf, nq2, {"h": (mf / V * kh, 0.0), "H": (mf / V * kH, 0.0), "A": (0.0, sgn * tb * mf / V)})
    tau = (MTAU, 1.0, {p: (Lam[p][2, 2].real, Lam[p][2, 2].imag) for p in Lam})
    return B.cR_bz(Lam, mass, [top(172.5, +1, 3 * 4 / 9), top(4.18, -1, 3 / 9), tau])


def htogg(sc, mt=172.5, mw=80.379):
    """R_gamma_gamma, HG eq. (3.42)-(3.46) (lam7=lam8=lam10=0)."""
    mh2 = MH**2
    def fx(x):
        return np.arcsin(np.sqrt(x)) ** 2 if x <= 1 else -0.25 * (np.log((1 + np.sqrt(1 - 1 / x + 0j)) / (1 - np.sqrt(1 - 1 / x + 0j))) - 1j * np.pi) ** 2
    # loop functions in terms of tau = 4 m^2 / m_h^2, x = tau
    def A12(t): return 2 * t + 2 * t * (1 - t) * fx(1 / t)
    def A1(t): return -2 - 3 * t - 3 * t * (2 - t) * fx(1 / t)
    def A00(t): return -t + t**2 * fx(1 / t)
    sba, cba, tb = sc["sba"], sc["cba"], sc["tb"]
    kt = sba - tb * cba
    s2, c2 = np.sin(sc["phi"]) ** 2, np.cos(sc["phi"]) ** 2
    s2phi = 2 * np.sin(sc["phi"]) * np.cos(sc["phi"])
    lam = (sba * sc["lam3"] * c2 - sba * sc["mu"] * s2phi / (np.sqrt(2) * V),
           sba * sc["lam3"] * s2 + sba * sc["mu"] * s2phi / (np.sqrt(2) * V))
    tW, tt = 4 * mw**2 / mh2, 4 * mt**2 / mh2
    num = sba * A1(tW) + (4 / 3) * kt * A12(tt)
    for l, m in zip(lam, (sc["m1"], sc["m2"])):
        num += l * V**2 / (2 * m**2) * A00(4 * m**2 / mh2)
    den = A1(tW) + (4 / 3) * A12(tt)
    return float(abs(num / den) ** 2)


def rgg_general(sc, trilin, mt=172.5, mw=80.379):
    """R_gamma_gamma with the charged-scalar trilinears of dipfull.charged_trilinears (HG eqs. 3.42-3.46 for l7=l8=l10=0)."""
    mh2 = MH**2
    def fx(x):
        return np.arcsin(np.sqrt(x)) ** 2 if x <= 1 else -0.25 * (np.log((1 + np.sqrt(1 - 1 / x + 0j)) / (1 - np.sqrt(1 - 1 / x + 0j))) - 1j * np.pi) ** 2
    def A12(t): return 2 * t + 2 * t * (1 - t) * fx(1 / t)
    def A1(t): return -2 - 3 * t - 3 * t * (2 - t) * fx(1 / t)
    def A00(t): return -t + t**2 * fx(1 / t)
    kt = sc["sba"] - sc["tb"] * sc["cba"]
    tW, tt = 4 * mw**2 / mh2, 4 * mt**2 / mh2
    num = sc["sba"] * A1(tW) + (4 / 3) * kt * A12(tt)
    for l, m in zip(trilin["h"], (sc["m1"], sc["m2"])):
        num += l * V**2 / (2 * m**2) * A00(4 * m**2 / mh2)
    return float(abs(num / (A1(tW) + (4 / 3) * A12(tt))) ** 2)


def complete_lfv(ob, x, eta):
    """V5 P0.4: replace the dipole-only mu->3e and the interference-envelope conversion screen in the observable dict by the evaluator of the included one-loop amplitudes
    (dipole + photon/Z penguins + boxes, zee/lfv_full.py); the superseded estimates are kept as *_old.  Called by evaluate unless LFV_FULL is off (then by the caller, after the cheap tests)."""
    from . import lfv_full as _LF
    ob["Cr_Au_old_lo"], ob["Cr_Au_old_hi"], ob["mu_3e_old"], ob["Cr_Al_old"] = ob["Cr_Au_lo"], ob["Cr_Au_hi"], ob["mu_3e"], ob["Cr_Al"]
    _o = _LF.lfv_observables(x, eta)
    ob["mu_3e"] = float(_o["mu_3e"]); ob["Cr_Au"] = float(_o["CR_Au"]); ob["Cr_Al"] = float(_o["CR_Al"]); ob["Cr_Ti"] = float(_o["CR_Ti"])
    ob["Cr_Au_lo"] = ob["Cr_Au_hi"] = ob["Cr_Au"]
    ob["lfv_complete"] = 1.0
    return ob


LFV_RECORD_KEYS = ("mu_e_g", "tau_mu_g", "tau_e_g", "mu_3e", "tau_3mu", "tau_mumue", "Cr_Au", "h_tau_mu", "h_tau_e")
OMITTED_LFV = ("Higgs penguins (h, H, A scalar mu-e-S couplings x light-quark Yukawas)", "scalar-quark overlaps S^(N) in mu-e conversion", "Goldstone/gauge-loop pieces beyond the W-photon set", "f-channel (|f| ~ 1e-6)")


def lfv_record(ob):
    """V6 P0.2: per-candidate LFV record.  Every limit (BOUNDS) with the value, ratio and status of the INCLUDED amplitudes (PASS/FAIL).  mu->3e and conversion are further
    marked UNRESOLVED_OMITTED while the omitted amplitudes (OMITTED_LFV) are neither computed nor bounded: 'included amplitudes pass' is not the full constraint.
    overall: FAIL if any included limit fails; UNRESOLVED if none fails but a omitted-amplitude control is open; PASS only if the control is done (ob['lfv_omitted_bounded'] == 1)."""
    rec = {}; fail = False
    for k in LFV_RECORD_KEYS:
        if k not in ob: continue
        lim = BOUNDS[k][0]; v = float(ob[k]); st = "PASS" if (np.isfinite(v) and v <= lim) else "FAIL"
        fail |= st == "FAIL"
        rec[k] = dict(value=v, limit=lim, ratio=v / lim, status=st)
    for k in ("mu_3e", "Cr_Au"):
        if k in rec and rec[k]["status"] == "PASS": rec[k]["status"] = "PASS_INCLUDED" if ob.get("lfv_omitted_bounded", 0.0) != 1.0 else "PASS"
    open_ = ob.get("lfv_omitted_bounded", 0.0) != 1.0
    return dict(items=rec, omitted=list(OMITTED_LFV), complete_validator=bool(ob.get("lfv_complete", 0.0) == 1.0),
                overall="FAIL" if fail else ("UNRESOLVED" if open_ else "PASS"))


def evaluate(x, ordering="NO", with_stu=True, eta=None):
    """eta = (l2, l7, l8, l9, l10, lh): free quartics entering R_gamma_gamma and the charged-scalar Barr-Zee loops
    (None = HG slice, l7 = l8 = l10 = 0). The same chi2 is used for search, acceptance and reporting."""
    sc = scalar_sector(x)
    f, Y = unpack(x)
    tb = sc["tb"]
    Lam, Dd = lepton_couplings(Y, sc)
    mass = {"h": MH, "H": sc["mH"], "A": sc["mA"]}
    M = N.mnu_hg_leading(f, M_LEP, Y, tb, sc["m1"], sc["m2"], sc["mu"])
    o = N.oscillation_observables(M, ordering)
    if ordering not in _NF:
        _NF[ordering] = _nf.NuFit(ordering)
    chi = _NF[ordering].chi2(o["s12sq"], o["s13sq"], o["s23sq"], o["dm21_eV2"], o["dm3l_eV2"], o["delta_deg"] % 360.)
    osc = np.array([np.sqrt(max(chi, 0.0))])
    ob = {}
    l7, l8, l10 = (0.0, 0.0, 0.0) if eta is None else (eta[1], eta[2], eta[4])
    trilin = DF.charged_trilinears(sc, l7, l8, l10)
    AL, AR = DF.amplitudes(Lam, mass, f, Dd, sc, trilin)
    for name, (i, j) in {"mu_e_g": (0, 1), "tau_e_g": (0, 2), "tau_mu_g": (1, 2)}.items():
        norm = 1.0 if name == "mu_e_g" else BR_TAU_LNUNU[i]
        ob[name] = norm * 48 * np.pi**3 * ALPHA / GF**2 * (abs(AL[i, j]) ** 2 + abs(AR[i, j]) ** 2)
    ALs, ARs = DF.sm_reference(sc)
    amom, dmom = DF.diagonal_moments(AL - ALs, AR - ARs)   # new physics only
    for nm, i in (("e", 0), ("mu", 1)):
        ob["da_" + nm] = abs(amom[i]); ob["das_" + nm] = amom[i]; ob["d_" + nm] = abs(dmom[i]); ob["d_" + nm + "_signed"] = dmom[i]   # EDM limits are on |d|; the signed value (CP-odd) is kept for regression
    # trilepton (3.9)
    cb = 1 / np.sqrt(1 + tb**2)
    g1 = {"h": sc["sba"] - tb * sc["cba"], "H": sc["cba"] + tb * sc["sba"], "A": -1j * tb}
    g2 = {"h": sc["cba"] / (np.sqrt(2) * cb), "H": -sc["sba"] / (np.sqrt(2) * cb), "A": 1j / (np.sqrt(2) * cb)}
    # HG (2.19): g1 = (-s_a/c_b, c_a/c_b, -i t_b), with s_a/c_b = s_ba... use kappa forms above
    for name, (Yd, Yr, xi) in {"tau_3mu": (Y[1, 2], Y[2, 1], 0.5), "tau_mumue": (Y[0, 2], Y[2, 0], 1.0)}.items():
        DLL = DRL = DLR = DRR = 0
        for p in ("h", "H", "A"):
            m2 = mass[p] ** 2
            DLL += -0.5 / m2 * np.conj(g2[p]) * Yd * np.conj(g1[p]) * MMU / V
            DRL += -0.5 / m2 * np.conj(g2[p]) * Yd * g1[p] * MMU / V
            DRR += -0.5 / m2 * g2[p] * np.conj(Yr) * g1[p] * MMU / V
            DLR += -0.5 / m2 * g2[p] * np.conj(Yr) * np.conj(g1[p]) * MMU / V
        ob[name] = BR_TAU_LNUNU[1] * (1 / (32 * GF**2)) * (xi * abs(DLL) ** 2 + xi * abs(DRR) ** 2 + abs(DLR) ** 2 + abs(DRL) ** 2)
    # generic tree-level l_I -> 3 l_j through h, H, A with the full coupling matrices (normalisation calibrated so that
    # it equals the HG (3.9) expression above on the HG slice; tests/test_texture.py); used for the relaxed texture
    def l3(I, j, xi):
        C = np.zeros((2, 2), complex)
        for p in ("h", "H", "A"):
            A_ = Lam[p]; m2 = mass[p] ** 2
            vI = (A_[j, I], np.conj(A_[I, j])); vj = (A_[j, j], np.conj(A_[j, j]))
            for a in range(2):
                for b in range(2): C[a, b] += vI[a] * vj[b] / m2
        return (1 / (32 * GF**2)) * (xi * abs(C[0, 0]) ** 2 + xi * abs(C[1, 1]) ** 2 + abs(C[0, 1]) ** 2 + abs(C[1, 0]) ** 2) * KAPPA3
    ob["tau_3mu_hg"] = ob["tau_3mu"]; ob["tau_3mu_gen"] = BR_TAU_LNUNU[1] * l3(2, 1, 0.5); ob["tau_3mu"] = ob["tau_3mu_gen"]; ob["mu_3e_tree"] = l3(1, 0, 0.5)
    # mu-e conversion (3.24)-(3.25)
    gLV = gRV = 0
    for p in ("h", "H", "A"):
        m2 = mass[p] ** 2
        w = abs(g2[p]) ** 2 * (ALPHA / (2 * np.pi)) * (-1.0 / (9 * m2)) * (4 + 3 * np.log(MTAU**2 / m2))
        for k in range(3):   # internal lepton k; only k=tau on the HG slice. Log cut at max(m_k, m_mu) for light k
            wk = w if k == 2 else abs(g2[p]) ** 2 * (ALPHA / (2 * np.pi)) * (-1.0 / (9 * m2)) * (4 + 3 * np.log(max(M_LEP[k], MMU) ** 2 / m2))
            gLV += wk * Y[k, 1] * np.conj(Y[k, 0]); gRV += wk * np.conj(Y[1, k]) * Y[0, k]
    # Monopole (photon-penguin) term, HG eq. (3.24)-(3.25); loop function checked numerically (gate1/cr_loop_check.py)
    cr_au_hg = (0.0974 * MMU**2.5) ** 2 * (abs(gLV) ** 2 + abs(gRV) ** 2) / 8.6e-18
    ob["Cr_Au_HG"] = cr_au_hg
    # Matching with Kitano-Koike-Okada: contact C (e gamma P mu)(p gamma p) gives omega = 4 |C|^2 V_p^2 with C = 4 pi alpha A,
    # which reproduces HG (3.24)-(3.25) exactly (an earlier version used omega = |C|^2 V^2/4, a factor 16 too small).
    ob["Cr_Au"] = cr_au_hg + 3.9e-3 * ob["mu_e_g"] if "cr" in ING else cr_au_hg   # "cr": add the dipole term
    # Al: V_p=0.0161, Gamma_capt=0.7054e6/s -> Cr_Al = 0.51 Cr_Au(monopole); dipole ratio 2.67e-3
    ob["Cr_Al"] = 0.51 * cr_au_hg + 2.67e-3 * ob["mu_e_g"]
    # tree-level scalar exchange (relaxed texture only: needs Y2^{e mu}, Y2^{mu e}); coherent N-bar N coupling kappa_p m_N f_N / v,
    # f_N = 0.30, quark couplings type-I-like (HG quark sector), KKO overlaps (Al: S_p+S_n = 0.0322; Au: 0.1532), added incoherently
    gS = np.zeros(2, complex)
    for p, kq in (("h", sc["sba"] - tb * sc["cba"]), ("H", sc["cba"] + tb * sc["sba"])):
        gS += np.array([Lam[p][0, 1], np.conj(Lam[p][1, 0])]) * kq * 0.939 * 0.30 / (V * mass[p] ** 2) * np.sqrt(2) / GF
    wS = 2 * GF**2 * MMU**5 * np.sum(abs(gS) ** 2)
    ob["Cr_Al_S"] = wS * 0.0322**2 / 4.643e-19; ob["Cr_Au_S"] = wS * 0.1532**2 / 8.6e-18
    if "cr" in ING: ob["Cr_Au"] += ob["Cr_Au_S"]
    ob["Cr_Al"] += ob["Cr_Al_S"]
    # interference envelope (dipole x non-dipole): Cr = |A_nd + s A_dip|^2 with a relative sign s = +-1 that is not computed; Cr_Au_lo/hi are the two extremes (A_nd^2 = monopole + scalar-exchange terms, A_dip^2 = 3.9e-3 B(mu->e gamma))
    a_nd = np.sqrt(cr_au_hg + ob["Cr_Au_S"]); a_dp = np.sqrt(3.9e-3 * ob["mu_e_g"])
    from . import flavour as _FL; ob["bsg_linear_ok"] = _FL.bsg_linear_ok(sc)
    ob["Btaunu_ratio"] = btaunu_ratio(Dd, sc, f)   # B->tau nu / SM from the doublet charged-scalar exchange, D_tt summed over both states
    from . import bmixing as _BM
    ob["dF2_ratio"] = _BM.dmBs_ratio(tb, sc["phi"], sc["m1"], sc["m2"]); ob["mHp_min"] = min(sc["m1"], sc["m2"])   # Delta m_Bs / SM: W-H_i, H_iH_j (incl. mixed) boxes, two charged eigenstates, no mass threshold (V5 P0.2)
    ob["Cr_Au_lo"] = (a_nd - a_dp) ** 2; ob["Cr_Au_hi"] = (a_nd + a_dp) ** 2
    ob["h_tau_mu"] = O.higgs_lfv_br(1, 2, Y, tb, sc["cba"]); ob["h_tau_e"] = O.higgs_lfv_br(0, 2, Y, tb, sc["cba"])
    ob["m_ee"] = abs(M[0, 0]) * 1e9
    # mu->3e: dipole-dominated estimate (photon penguin), Br ~ alpha/(3 pi) (ln(m_mu^2/m_e^2) - 11/4) Br(mu->e gamma); no tree-level Y_ee, Y_mu e on this slice
    ob["mu_3e"] = ALPHA / (3 * np.pi) * (np.log(MMU**2 / ME_**2) - 11 / 4) * ob["mu_e_g"] + ob["mu_3e_tree"]   # tree part vanishes on the HG slice
    if LFV_FULL: complete_lfv(ob, x, eta)
    ob["m_beta"] = float(np.sqrt(np.sum(abs(o["U"][0]) ** 2 * (o["masses_eV"]) ** 2)))
    ob["sum_m"] = float(np.sum(o["masses_eV"]))
    # chi2 pieces
    chi_b = {}
    for k, (lim, nrm) in BOUNDS.items():
        B_ = lim / nrm
        # continuous one-sided Gaussian surrogate centred at zero with sigma = limit/z (z = 1.645 for 90% CL, 1.949 for 95% CL)
        chi_b[k] = (ob[k] / B_) ** 2
    nat1 = 0.5 * V**2 * abs(Y[2, 1] * Y[1, 2]) * (tb / np.sqrt(1 + tb**2)) ** 2
    nat2 = 0.5 * V**2 * abs(Y[2, 0] * Y[0, 2]) * (tb / np.sqrt(1 + tb**2)) ** 2
    chi_b["nat_mu"] = max(0.0, (nat1 / (MMU * MTAU)) ** 2 - 1)   # continuous naturalness hinges (HG)
    chi_b["nat_e"] = max(0.0, (nat2 / (ME_ * MTAU)) ** 2 - 1)
    muB = KAPPA * 4 * np.pi * MH / sc["sba"]
    chi_b["nat_mu_trilinear"] = max(0.0, (sc["mu"] / muB) ** 2 - 1)
    # tree-level h1+, h2+ exchange in l_I -> l_J nu nu (HG eqs. 3.28-3.33; Crivellin et al. 2012.09845 eq. 2):
    # |A/A_SM|^2 = 1 + eps |f_IJ|^2, eps = sqrt2/(G_F Mt2^2), 1/Mt2^2 = s^2/m1^2 + c^2/m2^2
    uni, ob["delta_mu_e"] = universality(f, sc, Dd)   # delta_mu_e: G_F shift from muon decay (CKM unitarity), off-slice only
    chi_am = ((ob["das_mu"] - AMU) / AMU_SIGMA) ** 2 if "amu" in ING else 0.0   # a_mu^exp - a_mu^SM(WP25)
    chi_b["amu"] = chi_am
    chi_u = float(np.sum(univ_resid(uni) ** 2))
    chi_stu = 0.0; stu_v = (np.nan,) * 3
    if with_stu:
        stu_v = T.stu(sc["m1"], sc["m2"], sc["phi"], sc["mH"], sc["mA"], sc["cba"], mh=MH, hg_factor=STU_HG_LEGACY)
        d = np.array(stu_v) - STU_C
        chi_stu = float(d @ np.linalg.solve(STU_COV, d))
    # Higgs signals (approximate)
    kV = sc["sba"]; kt = sc["sba"] - tb * sc["cba"]; ktau = Lam["h"][2, 2].real * V / MTAU
    rgg = rgg_general(sc, trilin)
    gam = (BR_SM["bb"] * kt**2 + BR_SM["WW"] * kV**2 + BR_SM["gg"] * kt**2 + BR_SM["tt"] * ktau**2 + BR_SM["cc"] * kt**2
           + BR_SM["ZZ"] * kV**2 + BR_SM["gg_"] * rgg + BR_SM["Zg"] * 1.0)
    prod = 0.87 * kt**2 + 0.13 * kV**2
    mus = {"gg": prod * rgg / gam, "ZZ": prod * kV**2 / gam, "WW": prod * kV**2 / gam, "tt": prod * ktau**2 / gam,
           "bb": prod * kt**2 / gam}
    chi_h = sum(((mus[k] - HIGGS[k][0]) / HIGGS[k][1]) ** 2 for k in mus)
    chi_osc = float(np.sum(osc**2))
    # smooth residual vector for least squares (surrogate for the hinge-type bound terms)
    res = list(osc)
    for k, (lim, nrm) in BOUNDS.items():
        res.append(ob[k] / (lim / nrm))
    res.append(np.sqrt(chi_b["nat_mu"])); res.append(np.sqrt(chi_b["nat_e"]))
    res.append(np.sqrt(chi_b["nat_mu_trilinear"]))
    res.append((ob["das_mu"] - AMU) / AMU_SIGMA if "amu" in ING else 0.0)
    res.extend(univ_resid(uni))
    if with_stu:
        res.extend(np.linalg.solve(np.linalg.cholesky(STU_COV), np.array(stu_v) - STU_C))
    res.extend([(mus[k] - HIGGS[k][0]) / HIGGS[k][1] for k in mus])
    res.append(np.sqrt(1e3 * sc["pen"]))   # same weight as in chi2
    total = chi_osc + sum(chi_b.values()) + chi_u + chi_stu + chi_h + 1e3 * sc["pen"]
    chi_acc = chi_osc + chi_u + chi_stu + chi_am + 1e3 * sc["pen"] if STAT_V2 else total
    nat = {k: float(v) for k, v in chi_b.items() if k.startswith("nat")}
    # constrained residual of V2 (reference minimisation of chi2_acc on the hard-cut region): measured quantities + exact-penalty hinges of the hard limits
    if STAT_V2:
        hl = hard_limits()
        res_acc = list(osc) + list(univ_resid(uni)) + ([(ob["das_mu"] - AMU) / AMU_SIGMA] if "amu" in ING else [0.0])
        if with_stu: res_acc += list(np.linalg.solve(np.linalg.cholesky(STU_COV), np.array(stu_v) - STU_C))
        res_acc.append(np.sqrt(1e3 * sc["pen"]))
        res_acc += [30.0 * max(0.0, ob[k] / lim - 1.0) for k, lim in hl.items()]
        from . import bmixing as BM, btaunu_rule as BR
        res_acc += [30.0 * max(0.0, lo - ob[k], ob[k] - hi) for k, lo, hi in (("dF2_ratio", BM.R_MIN, BM.R_MAX), ("Btaunu_ratio", BR.R_MIN, BR.R_MAX))]
    else: res_acc = res
    return dict(chi2=total, chi2_acc=chi_acc, res_acc=np.array(res_acc, float), nat=nat, chi_osc=chi_osc, chi_bounds=chi_b, chi_univ=chi_u, chi_stu=chi_stu, chi_higgs=chi_h,
                pen=sc["pen"], res=np.array(res, float), obs=ob, sc=sc, osc=osc, stu=stu_v, mus=mus, rgg=rgg)


def provenance():
    """Input set actually in force (stored in every release record; V14 release freeze)."""
    return dict(zee_inputs="modern2026", stu_source="RPP 2026", experimental_inputs=EXPERIMENT)
