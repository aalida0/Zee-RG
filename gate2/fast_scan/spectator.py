"""Stage C: bounded derivative-free search over the six spectator quartics (eta) at fixed physical inputs x.
Objective = one-loop reach of rgfast2 (stops at perturbativity / Yukawa limit); BFB, unitarity, vacuum are NOT checked here,
so every result must be confirmed by the full evaluator (W.variant). Not a physics exclusion of anything."""
import numpy as np
from scipy.optimize import differential_evolution
import bench, wp3_boundary as W, matched_scales as MS
from zee import rgfast2 as F, hgmodel as H, vac, bfb2

ROBUST_SM = True   # reach = minimum also over the four SM-input variants of the full evaluator (sm_yt 1.02/0.98, sm_gs 1.03/0.97): a re-optimised point must not fail them
SM_LABELS = ('sm_yt_1.02', 'sm_yt_0.98', 'sm_gs_1.03', 'sm_gs_0.97')
USE_HB = False   # set by stage_c when HiggsTools is available: HB and HS from hcoll are then part of feasibility (the same cuts as the baseline)
DCHI = 1.0   # allowed rise of chi2_acc over the start point (sampling choice, recorded)

BOUNDS = [(-0.5, 1.5), (0.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (0.0, 2.0)]  # lam3 (x[15], free at fixed spectrum; same range as the sampler), lam2, l7, l8, l9, l10, lh (lam2, lh > 0)

def ep_shift(x, eta):
    """quartic matching shift of the 'ep' scheme at the default boundary (11 entries), or None if the matching is not valid. ~12 s: once per card.
    It is set by the physical spectrum (lam1, lam4, lam5, lam6) and moves by <0.002 when lam3 / eta change by O(0.1), so the search keeps it fixed."""
    sc, c = bench.coup(x, eta); ctl = W.controls(sc); Q, g = W.boundary_inputs(ctl["Q0"], "default")
    m = MS.do_match(c, sc, x, eta, Q, g, -sc["tb"], "ep", 1.0)
    return None if MS.match_valid(m) is not None else np.asarray(m["delta"], float)

def _reach_c(c, r, t0, beat, **sm):
    if beat is not None:   # cheap upper bound (perturbativity/Yukawa stop only): cannot beat `beat` -> skip the trajectory check
        ub = F.run(c, t0, r=r, **sm).t[-1] / np.log(10)
        if ub <= beat: return float(ub)
    grid = np.linspace(t0, np.log(1e19), 24)
    s = F.run(c, t0, r=r, scales=grid, **sm)
    for i in range(s.y.shape[1]):   # first grid scale where BFB / unitarity fails along the flow (stop of the run = perturbativity/Yukawa)
        ci = s.y[4:, i]
        if not (ci[10] > 0 and bfb2.min_vred(ci, refine=3) > 1e-6 and vac.unit_max(ci) <= 8 * np.pi): return float(s.t[max(i - 1, 0)] / np.log(10))
    return float(s.t[-1] / np.log(10))

def reach(x, eta, beat=None, delta=None):
    """log10(scale/GeV) of the fast flow (capped at 19); with `delta` the minimum over the tree boundary and the boundary shifted by the ep matching.
    None if the start is outside the domain."""
    sc, c = bench.coup(x, eta); ctl = W.controls(sc)
    if not ctl["domain_ok"]: return None
    t0 = np.log(ctl["Q0"]); r = -sc["tb"]
    runs = [{}]
    if ROBUST_SM:
        for lab in SM_LABELS:
            _, g = W.boundary_inputs(ctl["Q0"], lab); runs.append(dict(g=tuple(g[:3]), yt=float(g[3])))
    cs = [c] if delta is None else [c, c + delta]
    return min(_reach_c(cc, r, t0, beat, **sm) for cc in cs for sm in runs)

def _xe(x, p):
    x = np.array(x, float); x[15] = p[0]; return x, np.asarray(p[1:], float)

def feasible(x, eta, order, chi0, delta=None):
    """start-scale BFB/unitarity/perturbativity (as the baseline rg_start cut), pen==0 and chi2_acc <= chi0 + DCHI."""
    sc, c = bench.coup(x, eta)
    for cc in ([c] if delta is None else [c, c + delta]):
        if not (cc[10] > 0 and bfb2.min_vred(cc, refine=3) > 1e-6 and vac.unit_max(cc) <= 8 * np.pi and np.abs(cc).max() <= 4 * np.pi): return False
    e = H.evaluate(list(x), order, eta=eta)
    if not (e["pen"] == 0 and e["chi2_acc"] <= chi0 + DCHI): return False
    if USE_HB:
        import hcoll, accept as AC
        col, _ = hcoll.run(x, eta, ordering=order)
        return bool(col["HB_allowed"]) and col["HS_chi2"] - AC.HSREF <= AC.HS_DCHI2
    return True

def search(x, eta0, order, seed=0, maxiter=10, popsize=6, delta=None):
    """Returns (best_x, best_eta, best_reach, start_reach). The start point is included in the initial population."""
    x = np.asarray(x, float); eta0 = np.asarray(eta0, float); p0 = np.r_[x[15], eta0]
    r0 = reach(x, eta0, delta=delta)
    if r0 is None: return x, eta0, None, None
    chi0 = H.evaluate(list(x), order, eta=eta0)["chi2_acc"]
    def f(p):
        xx, ee = _xe(x, p); r = reach(xx, ee, beat=r0 + 1e-9, delta=delta)
        if r is None: return 0.0
        if r > r0 + 1e-9 and not feasible(xx, ee, order, chi0, delta): return 1.0   # infeasible: worse than any real reach
        return -r
    n = len(BOUNDS); init = np.vstack([p0, np.random.default_rng(seed).uniform(*zip(*BOUNDS), size=(popsize * n - 1, n))])
    init = np.clip(init, *zip(*BOUNDS))
    res = differential_evolution(f, BOUNDS, init=init, maxiter=maxiter, tol=0, seed=seed, polish=False, updating="immediate")
    xb, eb = _xe(x, res.x); return xb, eb, float(-res.fun), r0
