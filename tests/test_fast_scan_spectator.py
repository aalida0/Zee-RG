import sys, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "gate2")]
import gate2.fast_scan.env  # noqa: F401
import numpy as np
from gate2.fast_scan import reconstruct as R, spectator as S

def test_search_never_worse_and_feasible():
    recs = [R.stage_b(r) for r in R.stage_a("NO", "highscale", 0, 600, R.sampling_box("NO"), osc_max=30.0) if r["status"] == "ok"]
    c = next(r for r in recs if r.get("screen") == "pass" and r["root"] == 0)
    x, eta = np.array(c["x"]), np.array(c["eta"])
    xb, eb, r1, r0 = S.search(x, eta, "NO", maxiter=2, popsize=4)
    assert r1 >= r0 - 1e-9
    assert np.allclose(np.delete(xb, 15), np.delete(x, 15))          # only lam3 moves among x
    assert all(lo <= v <= hi for v, (lo, hi) in zip(np.r_[xb[15], eb], S.BOUNDS)) or np.allclose(np.r_[xb[15], eb], np.r_[x[15], eta])

def test_reach_with_ep_shift_is_a_minimum():
    recs = [R.stage_b(r) for r in R.stage_a("NO", "highscale", 0, 600, R.sampling_box("NO"), osc_max=30.0) if r["status"] == "ok"]
    c = next(r for r in recs if r.get("screen") == "pass")
    x, eta = np.array(c["x"]), np.array(c["eta"])
    d = np.zeros(11); d[0] = -0.08                      # a lam1 shift of the size seen in the ep matching
    assert S.reach(x, eta, delta=d) <= S.reach(x, eta) + 1e-12
    assert S.reach(x, eta, delta=np.zeros(11)) == S.reach(x, eta)

def test_reach_with_sm_variants_is_a_minimum():
    recs = [R.stage_b(r) for r in R.stage_a("NO", "highscale", 0, 600, R.sampling_box("NO"), osc_max=30.0) if r["status"] == "ok"]
    c = next(r for r in recs if r.get("screen") == "pass")
    x, eta = np.array(c["x"]), np.array(c["eta"])
    S.ROBUST_SM = False; r0 = S.reach(x, eta); S.ROBUST_SM = True
    assert S.reach(x, eta) <= r0 + 1e-12
