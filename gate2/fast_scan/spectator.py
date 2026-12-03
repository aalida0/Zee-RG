"""Stage C: bounded derivative-free search over the six spectator quartics (eta) at fixed physical inputs x.
Objective = one-loop reach of rgfast2 (stops at perturbativity / Yukawa limit); BFB, unitarity, vacuum are NOT checked here,
so every result must be confirmed by the full evaluator (W.variant). Not a physics exclusion of anything."""
import numpy as np
from scipy.optimize import differential_evolution
import bench, wp3_boundary as W
from zee import rgfast2 as F, hgmodel as H, vac, bfb2

USE_HB = False   # set by stage_c when HiggsTools is available: HB and HS from hcoll are then part of feasibility (the same cuts as the baseline)
HB_TRIES = 12   # final-population members checked with HB/HS per card
DCHI = 1.0   # allowed rise of chi2_acc over the start point (sampling choice, recorded)

BOUNDS = [(-0.5, 1.5), (0.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (-2.0, 2.0), (0.0, 2.0)]  # lam3 (x[15], free at fixed spectrum; same range as the sampler), lam2, l7, l8, l9, l10, lh (lam2, lh > 0)

def reach(x, eta, beat=None):
    """log10(scale/GeV) where the fast one-loop run stops (capped at 19), or None if the start is outside the domain."""
    sc, c = bench.coup(x, eta); ctl = W.controls(sc)
    if not ctl["domain_ok"]: return None
    t0 = np.log(ctl["Q0"])
    if beat is not None:   # cheap upper bound (perturbativity/Yukawa stop only): cannot beat `beat` -> skip the trajectory check
        ub = F.run(c, t0, r=-sc["tb"]).t[-1] / np.log(10)
        if ub <= beat: return float(ub)
    grid = np.linspace(t0, np.log(1e19), 24)
    s = F.run(c, t0, r=-sc["tb"], scales=grid)
    for i in range(s.y.shape[1]):   # first grid scale where BFB / unitarity fails along the flow (stop of the run = perturbativity/Yukawa)
        ci = s.y[4:, i]
        if not (ci[10] > 0 and bfb2.min_vred(ci, refine=3) > 1e-6 and vac.unit_max(ci) <= 8 * np.pi): return float(s.t[max(i - 1, 0)] / np.log(10))
    return float(s.t[-1] / np.log(10))

def _xe(x, p):
    x = np.array(x, float); x[15] = p[0]; return x, np.asarray(p[1:], float)

def feasible(x, eta, order, chi0, hb=False):
    """start-scale BFB/unitarity/perturbativity (as the baseline rg_start cut), pen==0 and chi2_acc <= chi0 + DCHI."""
    sc, c = bench.coup(x, eta)
    if not (c[10] > 0 and bfb2.min_vred(c, refine=3) > 1e-6 and vac.unit_max(c) <= 8 * np.pi and np.abs(c).max() <= 4 * np.pi): return False
    e = H.evaluate(list(x), order, eta=eta)
    if not (e["pen"] == 0 and e["chi2_acc"] <= chi0 + DCHI): return False
    if hb:
        import hcoll, accept as AC
        col, _ = hcoll.run(x, eta, ordering=order)
        return bool(col["HB_allowed"]) and col["HS_chi2"] - AC.HSREF <= AC.HS_DCHI2
    return True

def search(x, eta0, order, seed=0, maxiter=10, popsize=6):
    """Returns (best_x, best_eta, best_reach, start_reach). The start point is included in the initial population."""
    x = np.asarray(x, float); eta0 = np.asarray(eta0, float); p0 = np.r_[x[15], eta0]
    r0 = reach(x, eta0)
    if r0 is None: return x, eta0, None, None
    chi0 = H.evaluate(list(x), order, eta=eta0)["chi2_acc"]
    def f(p):
        xx, ee = _xe(x, p); r = reach(xx, ee, beat=r0 + 1e-9)
        if r is None: return 0.0
        if r > r0 + 1e-9 and not feasible(xx, ee, order, chi0): return 1.0   # infeasible: worse than any real reach (cheap checks only; HB/HS below)
        return -r
    n = len(BOUNDS); init = np.vstack([p0, np.random.default_rng(seed).uniform(*zip(*BOUNDS), size=(popsize * n - 1, n))])
    init = np.clip(init, *zip(*BOUNDS))
    res = differential_evolution(f, BOUNDS, init=init, maxiter=maxiter, tol=0, seed=seed, polish=False, updating="immediate")
    if not USE_HB:
        xb, eb = _xe(x, res.x); return xb, eb, float(-res.fun), r0
    # HiggsTools is too slow for the objective (hours per file): check HB/HS only on the best distinct final-population members, best reach first
    order_ = np.argsort(res.population_energies)
    for i in order_[:HB_TRIES]:
        e = res.population_energies[i]
        if -e <= r0 + 1e-9: break
        xx, ee = _xe(x, res.population[i])
        if feasible(xx, ee, order, chi0, hb=True): return xx, ee, float(-e), r0
    return x, eta0, r0, r0
