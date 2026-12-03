import sys, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]; sys.path[:0] = [str(ROOT), str(ROOT / "gate2")]
import gate2.fast_scan.env  # noqa: F401
import numpy as np
from gate2.fast_scan import reconstruct as R
from zee import lfv_full as LF
from gate2.lfv_supplement import supplemental

def test_supplement_runs_and_is_conditional():
    recs = [R.stage_b(r) for r in R.stage_a("NO", "highscale", 0, 600, R.sampling_box("NO"), osc_max=30.0) if r["status"] == "ok"]
    c = next(r for r in recs if r.get("screen") == "pass")
    x, eta = np.array(c["x"]), np.array(c["eta"])
    sm = json.load(open(ROOT / "external/sarah/zeerg_lfv_reference_sm.json"))
    out = LF.fixed_order_observables(x, eta, sm, n=6); s = supplemental(x, eta, out)
    assert set(s["tau3_ratio"]) == {"eee", "mumumu", "emumu", "muee", "mm_eplus", "ee_muplus"} and len(s["pseudoscalar_ratio"]) == 6
    assert all(np.isfinite(v) and v >= 0 for v in list(s["tau3_ratio"].values()) + list(s["pseudoscalar_ratio"].values()))
    assert out["overall"] == "UNRESOLVED"
