"""python -I scripts/fast_scan/lfv_table.py MINLOG BASEDIR [BASEDIR ...]     (BASEDIR holds in/ and out/ of an L3 condor run)
LFV rates for the cards whose 18-variant robust minimum is >= MINLOG: value, ratio to the current limit, ratio to an approximate projected sensitivity. LFV stays CONDITIONAL:
included diagrams only (zee.lfv_full fixed-order evaluator), tau subsets from lfv_supplement; no PASS is claimed. SENS values are approximate public design numbers: verify before quoting."""
import sys, os, gzip, json, glob
sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))]
import gate2.fast_scan.env  # noqa: F401
import numpy as np
from zee import lfv_full as LF
SENS = dict(mu_e_g=6e-14, mu_3e=1e-16, Cr_Al=3e-17, tau_mu_g=1e-9, tau_e_g=1e-9, tau_3mu=5e-10)   # MEG II, Mu3e II, Mu2e/COMET, Belle II (approximate)
sm = json.load(open(os.path.join(os.path.dirname(LF.__file__), "..", "external/sarah/zeerg_lfv_reference_sm.json")))
mn = float(sys.argv[1])
for base in sys.argv[2:]:
    for f in sorted(glob.glob(base + "/out/*.jsonl.gz")):
        r = json.loads(next(iter(gzip.open(f, "rt")))); v = r.get("rg_variants") or {}
        L = [x["log10"] if x["log10"] is not None else (16.0 if x["status"] == "ceiling" else None) for x in v.values()]
        if len(v) < 18 or any(x is None for x in L) or min(L) < mn: continue
        c = json.loads(next(iter(gzip.open(f.replace("/out/", "/in/"), "rt"))))
        o = LF.fixed_order_observables(np.array(c["x"]), np.array(c["eta"]), sm, n=6); s = o["screen"]
        ob = o["observables"]; row = {}
        for k in ("mu_e_g", "mu_3e", "Cr_Au", "Cr_Al", "tau_mu_g", "tau_3mu"):
            lim = s[k]["limit"] if k in s else None      # Cr_Al: no current-limit entry in the screen (Au is), projected only
            row[k] = (float("%.2g" % ob[k]), None if lim is None else float("%.1e" % (ob[k] / lim)), float("%.1e" % (ob[k] / SENS[k])) if k in SENS else None)
        print(r["proposal_id"], "root", r["root"], "robust_min", round(min(L), 2), "| value, /limit, /projected:", row)
