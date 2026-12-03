"""python -I scripts/fast_scan/digest.py REFERENCE_UB.json STAGE_D.jsonl.gz [...]   (window: chi2_acc <= reference + 10, per ordering)
Per file: baseline PASS cards, in-window, DISTINCT proposals (either root), central tree/default RG reach counts, LFV and RG status. Prints only."""
import sys, gzip, json, collections
ref = json.load(open(sys.argv[1])); W = 10.0
for f in sys.argv[2:]:
    rows = [json.loads(l) for l in gzip.open(f, "rt")]
    if not rows: print(f.split("/")[-1], "no cards"); continue
    o = rows[0]["proposal_id"].split("-")[0]; cap = ref[o]["chi2_acc"] + W
    ok = [r for r in rows if r.get("baseline_status") == "PASS" and (r.get("chi2_acc") or 1e9) <= cap]
    lg = lambda r: (r.get("rg_variants", {}).get("tree/default") or {}).get("log10")
    best = {}
    for r in ok:
        if lg(r) is not None: best[r["proposal_id"]] = max(best.get(r["proposal_id"], 0), lg(r))
    L = sorted(best.values()); n = lambda t: sum(x >= t for x in L)
    print(f.split("/")[-1], dict(cards=len(rows), pass_in_window=len(ok), proposals=len({r["proposal_id"] for r in ok}),
          reach_ge8=n(8), ge10=n(10), ge12=n(12), ge16=n(16), max=round(L[-1], 2) if L else None,
          rg=dict(collections.Counter((r.get("rg_variants", {}).get("tree/default") or {}).get("status") for r in ok)),
          lfv=dict(collections.Counter(r.get("lfv_overall") for r in ok))))
