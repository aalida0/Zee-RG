"""python -I scripts/fast_scan/reference.py OUT.json STAGE_D1.jsonl.gz [STAGE_D2 ...]
Per ordering: lowest chi2_acc among cards whose baseline PASSed (restricted scope, real HiggsTools). This is an UPPER BOUND on the feasible minimum (reference
for the delta-chi2 window), not a fit; a larger value only widens the window. Refuses to overwrite OUT."""
import sys, gzip, json
from pathlib import Path
out = Path(sys.argv[1])
if out.exists(): raise SystemExit("refusing to overwrite " + str(out))
best = {}
for f in sys.argv[2:]:
    for l in gzip.open(f, "rt"):
        r = json.loads(l)
        if r.get("baseline_status") != "PASS": continue
        o = r["proposal_id"].split("-")[0]
        if o not in best or r["chi2_acc"] < best[o]["chi2_acc"]:
            best[o] = dict(chi2_acc=r["chi2_acc"], proposal_id=r["proposal_id"], root=r["root"], channel=r["channel"], file=Path(f).name, kind="upper_bound_on_feasible_minimum")
out.write_text(json.dumps(best, indent=1)); print(json.dumps(best, indent=1))
