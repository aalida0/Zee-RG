"""python -I scripts/fast_scan/agreement.py STAGE_C_DIR STAGE_D_DIR   (files with the same name; join on proposal_id, root)
Fast-screen reach (Stage C, reach_new) vs full central RG tree/default log10 (Stage D) for cards with a baseline PASS. 'ceiling' cards are right-censored at 16."""
import sys, gzip, json, glob, os
import numpy as np
d = []
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.jsonl.gz"))):
    g = os.path.join(sys.argv[2], os.path.basename(f))
    if not os.path.exists(g): continue
    fast = {(r["proposal_id"], r["root"]): r["reach_new"] for r in map(json.loads, gzip.open(f, "rt"))}
    for r in map(json.loads, gzip.open(g, "rt")):
        v = (r.get("rg_variants", {}).get("tree/default") or {})
        if r.get("baseline_status") == "PASS" and v.get("log10") is not None and (r["proposal_id"], r["root"]) in fast:
            d.append((fast[(r["proposal_id"], r["root"])], v["log10"]))
a = np.array(d); diff = a[:, 0] - a[:, 1]
print(dict(n=len(a), fast_minus_full_quantiles_10_50_90=np.percentile(diff, [10, 50, 90]).round(2).tolist(), abs_median=round(float(np.median(abs(diff))), 2),
           within_0p5=round(float(np.mean(abs(diff) <= 0.5)), 2), within_1=round(float(np.mean(abs(diff) <= 1)), 2),
           fast_ge12_full_lt12=int(np.sum((a[:, 0] >= 12) & (a[:, 1] < 12))), fast_lt12_full_ge12=int(np.sum((a[:, 0] < 12) & (a[:, 1] >= 12))),
           both_ge12=int(np.sum((a[:, 0] >= 12) & (a[:, 1] >= 12)))))
