import numpy as np, collections, pytest
from gate2.fast_scan import reconstruct as R, sampling as S
from zee import inverse as I, hgmodel as H
NU = dict(s12=(.27, .35), s23=(.43, .6), s13=(.02, .024), dm21=(6.9e-5, 8.1e-5), dm3=(2.4e-3, 2.6e-3))

def test_eigenmass_splittings():
    for o in ("NO", "IO"):
        m = R.eigenmasses(o, 0.005, 7.49e-5, 2.5e-3)
        assert abs(m[1]**2 - m[0]**2 - 7.49e-5) < 1e-12
        assert abs(abs(m[2]**2 - m[1]**2) - 2.5e-3) < 1e-12 if o == "IO" else abs(m[2]**2 - m[0]**2 - 2.5e-3) < 1e-12

@pytest.mark.parametrize("order", ["NO", "IO"])
def test_ok_cards_close_the_matrix_for_both_roots(order):
    recs = R.stage_a(order, "broad", 0, 400, NU); st = collections.Counter(r["status"] for r in recs)
    ok = [r for r in recs if r["status"] == "ok"]; assert ok and set(r["root"] for r in ok) == {0, 1}
    o = S.draw(order, "broad", 0, 400, NU, H.TB_MAX); idx = {str(p): i for i, p in enumerate(o["proposal_id"])}
    for r in ok[:25]:
        x = np.array(r["x"]); sc = H.scalar_sector(x); _, M = R.target(o, idx[r["proposal_id"]], order)
        Mf = I.forward(x[:11], sc["tb"], sc["m1"], sc["m2"], sc["mu"])
        assert np.allclose(np.sort(np.linalg.svd(Mf, compute_uv=False)), np.sort(np.linalg.svd(M, compute_uv=False)), rtol=1e-6)
    assert all(k in {"ok", "no_chart", "scalar_domain", "sum_mass", "recon_failed", "yukawa_bound"} for k in st)

def test_sampling_box_is_ordered_and_positive():
    for o in ("NO", "IO"):
        b = R.sampling_box(o); assert all(lo < hi for lo, hi in b.values()) and b["dm3"][0] > 0 and b["dm21"][0] > 0

def test_stage_b_fields_and_stale_cuts_not_applied():
    recs = [r for r in R.stage_a("NO", "highscale", 0, 256, R.sampling_box("NO")) if r["status"] == "ok"][:3]; assert recs
    for r in recs:
        b = R.stage_b(r); assert b["screen"] == "pass" or b["screen"].startswith("fail:") or b["screen"] == "eval_error"
        assert "ratios" in b and not (R.STALE & set(b["screen"][5:].split(",")))
