"""python -I scripts/fast_scan/export_witness.py MINLOG OUT.json BASEDIR [BASEDIR ...]     (BASEDIR holds in/ and out/ of an L3 condor run)
Robust L3 cards (all 18 RG variants >= MINLOG) as witness candidates for the native SARAH/SPheno/FlavorKit cross-check: x, eta (all the SARAH-side translator needs),
the evaluator-format model point (masses, quartics, D_LR, Fzee, rotations) and OUR predicted rates for comparison. Conditional LFV; status is a candidate, not a validated witness."""
import sys, os, gzip, json, glob
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT]
import gate2.fast_scan.env  # noqa: F401
import numpy as np
from zee import hgmodel as H, lfv_full as LF
from gate2.lfv_fixed_order import model_point
out, mn = sys.argv[2], float(sys.argv[1])
if os.path.exists(out): raise SystemExit("refusing to overwrite " + out)
sm = json.load(open(os.path.join(ROOT, "external/sarah/zeerg_lfv_reference_sm.json"))); B = {}
for base in sys.argv[3:]:
    for f in sorted(glob.glob(base + "/out/*.jsonl.gz")):
        r = json.loads(next(iter(gzip.open(f, "rt")))); v = r.get("rg_variants") or {}
        L = [x["log10"] if x["log10"] is not None else (16.0 if x["status"] == "ceiling" else None) for x in v.values()]
        if len(v) < 18 or any(x is None for x in L) or min(L) < mn: continue
        c = json.loads(next(iter(gzip.open(f.replace("/out/", "/in/"), "rt")))); x, eta = np.array(c["x"]), np.array(c["eta"])
        sc = H.scalar_sector(list(x)); fm, Y = H.unpack(x); _, Dd = H.lepton_couplings(Y, sc); o = LF.fixed_order_observables(x, eta, sm, n=6)
        B[f"{r['proposal_id']}_root{r['root']}_{os.path.basename(base.rstrip('/'))}"] = dict(
            cand=r["proposal_id"], root=r["root"], x=x.tolist(), eta=eta.tolist(), chi2_acc=c.get("chi2_acc"), rg_robust_min_log10=round(min(L), 3),
            model_point=model_point(sc, fm, Dd, eta, H.MH), our_rates={k: float(val) for k, val in o["observables"].items()},
            our_limits={k: s["limit"] for k, s in o["screen"].items()}, status="CANDIDATE_NOT_VALIDATED_LFV_CONDITIONAL")
json.dump(dict(v=LF.V, mh=H.MH, m_lep=list(map(float, LF.M)), benchmarks=B), open(out, "x"), indent=1, default=float); print(len(B), "candidates ->", out)
