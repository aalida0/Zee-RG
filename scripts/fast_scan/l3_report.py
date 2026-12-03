"""python -I scripts/fast_scan/l3_report.py DIR_OR_FILES...   One line per L3 card (18 RG variants) and a per-proposal summary.
log10 minimum/maximum over the variants that carry a scale (physical_failure or ceiling=16, right-censored); incomplete = some variant unresolved."""
import sys, gzip, json, glob, os, collections
files = [g for a in sys.argv[1:] for g in (sorted(glob.glob(os.path.join(a, "*.jsonl.gz"))) if os.path.isdir(a) else [a])]
byprop = collections.defaultdict(list)
for f in files:
    for r in map(json.loads, gzip.open(f, "rt")):
        v = r.get("rg_variants") or {}
        L = {k: (x["log10"] if x["log10"] is not None else (16.0 if x["status"] == "ceiling" else None)) for k, x in v.items()}
        ok = {k: x for k, x in L.items() if x is not None}; mn = min(ok.values()) if ok else None
        lo = sorted(k for k, x in ok.items() if x < 12)[:3]; s = r.get("lfv_supp") or {}
        row = dict(pid=r["proposal_id"], root=r["root"], chi2=round(r.get("chi2_acc") or 0, 2), base=r.get("baseline_status"), n_var=len(v), n_scale=len(ok),
                   default=round(L.get("tree/default") or -1, 2), min=None if mn is None else round(mn, 2), max=round(max(ok.values()), 2) if ok else None,
                   tier=(r.get("rg_assessment") or {}).get("tier_status"), below12=lo, lfv=r.get("lfv_overall"),
                   tau3=s.get("max_tau3"), ps=s.get("max_pseudoscalar"), err=r.get("error") or s.get("error"))
        byprop[r["proposal_id"]].append(row); print(json.dumps(row))
print("\nPER PROPOSAL (robust minimum over both roots' 18 variants)")
for p, rows in sorted(byprop.items()):
    m = [x["min"] for x in rows if x["min"] is not None]
    print(p, "roots", len(rows), "baseline", [x["base"] for x in rows], "robust_min", min(m) if m else None, "tiers", [x["tier"] for x in rows])
