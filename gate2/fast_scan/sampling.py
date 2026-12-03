"""Deterministic, random-access Sobol proposals: one scrambled stream per (ordering, channel); a proposal is identified by its stream index, so
any shard [start, start+n) gives the same rows however the work is split or resumed. Intervals are sampling aids, not cuts (see handoff 3.2-3.4).
Channels (GPT decision): broad 25%, highscale 50%, lfv 25%.  Mass ratio, H-A and mixing strata follow handoff 3.2; lightest mass mixes linear and log."""
import hashlib
import warnings
import numpy as np
from scipy.stats import qmc, norm

CHANNELS = ("broad", "highscale", "lfv")
DIM = 28
C_ST = 27   # oscillation-target stratum selector: <BIASED_FRAC high-likelihood (truncated gaussian), else uniform box
BIASED_FRAC = 0.7
# column map of the unit cube
(C_M1, C_R, C_MH, C_DS, C_DM, C_TB, C_CS, C_CM, C_PHI, C_L3, C_S12, C_S23, C_S13, C_DEL, C_A21, C_A31, C_ML, C_MLM, C_DM21, C_DM3, C_YET, C_YS,
 C_E2, C_E7, C_E8, C_E9, C_E10) = range(27)   # last 5 + C_E2 are eta; lambda_h reuses C_YS-1 slot below


def _seed(order, channel):
    return int.from_bytes(hashlib.sha256(f"zee-fast-v2|{order}|{channel}".encode()).digest()[:8], "little")


def unit_block(order, channel, start, n):
    """Rows start..start+n-1 of the scrambled Sobol stream; identical for any partition of the index range."""
    s = qmc.Sobol(DIM, scramble=True, seed=_seed(order, channel))
    if start: s.fast_forward(start)   # scipy fast_forward(0) overflows
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')   # power-of-two balance warning: blocks are index ranges, balance is documented as approximate
        return s.random(n)


def _lin(u, a, b): return a + (b - a) * u
def _log(u, a, b): return np.exp(_lin(u, np.log(a), np.log(b)))


TB_MIN = 0.1   # lower tan(beta) edge of the log-uniform sampling box (was 0.3; extended 2026-12-03 because robust points accumulated at the edge). A sampling choice, not a cut.


def draw(order, channel, start, n, nu, tb_max, mh=125.13):
    """nu: dict of ordering-specific sampling boxes from the pinned NuFIT table: s12,s23,s13 (lo,hi), dm21 (lo,hi) eV^2, dm3 (lo,hi) eV^2 (|signed|)."""
    if channel not in CHANNELS: raise ValueError(channel)
    u = unit_block(order, channel, start, n); o = {}
    o["proposal_id"] = np.array([f"{order}-{channel}-{i}" for i in range(start, start + n)])
    broad, hs = channel == "broad", channel == "highscale"
    m1 = _log(u[:, C_M1], 100, 20000 if broad else 2000); ratio_max = 10 if broad else 3
    o["m1"] = m1; o["m2"] = m1 * _log(u[:, C_R], 1.0, ratio_max)
    o["mH"] = _log(u[:, C_MH], 150, 5000 if broad else 2000)
    k = (u[:, C_DS] * 3).astype(int).clip(0, 2); mag = np.where(k == 0, _log(u[:, C_DM], 1e-5, 1e-2), np.where(k == 1, _log(u[:, C_DM], 1e-2, .5), _log(u[:, C_DM], .5, 2.0)))
    o["dHA"] = mag * np.where((u[:, C_DS] * 3) % 1 < .5, 1.0, -1.0)   # sign from the stratum variable's fractional part: independent of magnitude
    o["tb"] = _log(u[:, C_TB], TB_MIN, tb_max if broad else 1.5)
    kc = (u[:, C_CS] * 3).astype(int).clip(0, 2); cm = np.where(kc == 0, _log(u[:, C_CM], 1e-5, 1e-3), np.where(kc == 1, _log(u[:, C_CM], 1e-3, 1e-2), _log(u[:, C_CM], 1e-2, 1e-1)))
    o["c"] = cm * np.where((u[:, C_CS] * 3) % 1 < .5, 1.0, -1.0)
    o["phi"] = _lin(u[:, C_PHI], 0, np.pi / 2); o["lam3"] = _lin(u[:, C_L3], -.5, 1.5)
    biased = u[:, C_ST] < BIASED_FRAC; o["biased_osc"] = biased
    def tg(col, mu, sg, lo=-np.inf, hi=np.inf):   # +-3 sigma truncated gaussian from a unit variate
        a, b = norm.cdf(-3), norm.cdf(3); return np.clip(mu + sg * norm.ppf(a + (b - a) * u[:, col]), lo, hi)
    g = nu["gauss"]
    o["s12"] = np.where(biased, tg(C_S12, *g["s12"]), _lin(u[:, C_S12], *nu["s12"]))
    o["s13"] = np.where(biased, tg(C_S13, *g["s13"]), _lin(u[:, C_S13], *nu["s13"]))
    o["s23"] = _lin(u[:, C_S23], *nu["s23"])                                  # flat across the octants
    dlo, dhi = np.radians(nu["delta_deg"]); dhi = dhi + 2 * np.pi if dhi < dlo else dhi
    o["delta"] = np.mod(_lin(u[:, C_DEL], dlo, dhi), 2 * np.pi); o["alpha21"] = _lin(u[:, C_A21], 0, 2 * np.pi); o["alpha31"] = _lin(u[:, C_A31], 0, 2 * np.pi)
    lm_hi = .030 if order == "NO" else .015
    ml = np.where(u[:, C_MLM] < .15, 0.0, np.where(u[:, C_MLM] < .575, _lin(u[:, C_ML], 0, lm_hi), _log(u[:, C_ML], 1e-5, lm_hi)))   # zero / linear / log channels
    o["m_light"] = ml
    o["dm21"] = np.where(biased, tg(C_DM21, *g["dm21"]), _lin(u[:, C_DM21], *nu["dm21"])); o["dm3"] = np.where(biased, tg(C_DM3, *g["dm3"]), _lin(u[:, C_DM3], *nu["dm3"]))
    o["y_et"] = _log(u[:, C_YET], 1e-7, 1e-2) * np.where(u[:, C_YS] < .5, 1.0, -1.0)
    big = lambda col: _lin(u[:, col], -3, 3)
    o["eta"] = np.stack([(_lin(u[:, C_E2], .01, .5) if not broad else abs(big(C_E2))), (_lin(u[:, C_E7], -.3, .3) if not broad else big(C_E7)),
                         (_lin(u[:, C_E8], -.3, .8) if not broad else big(C_E8)), (_lin(u[:, C_E9], -.3, .8) if not broad else big(C_E9)),
                         (_lin(u[:, C_E10], -.3, .3) if not broad else big(C_E10)), (_lin(u[:, C_YS], .01, .5) if not broad else abs(big(C_YS)))], 1)
    return o
