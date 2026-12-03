"""python -I scripts/fast_scan/select_high.py MINLOG STAGE_C_DIR STAGE_D_DIR OUTPREFIX
Stage-D-ready cards (from the Stage C records) whose Stage D baseline PASSed and whose central tree/default log10 >= MINLOG. Writes OUTPREFIX_NO.jsonl.gz and
OUTPREFIX_IO.jsonl.gz (refuses to overwrite). A selection for the full-variant (L3) run, not a physics cut: all other cards stay in the archive."""
import sys, gzip, json, glob, os
minlog, cdir, ddir, pre = float(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4]
keep = {"NO": [], "IO": []}
for f in sorted(glob.glob(os.path.join(ddir, "*.jsonl.gz"))):
    g = os.path.join(cdir, os.path.basename(f))
    if not os.path.exists(g): continue
    cards = {(r["proposal_id"], r["root"]): r for r in map(json.loads, gzip.open(g, "rt"))}
    for r in map(json.loads, gzip.open(f, "rt")):
        v = (r.get("rg_variants", {}).get("tree/default") or {}).get("log10")
        if r.get("baseline_status") == "PASS" and v is not None and v >= minlog and (r["proposal_id"], r["root"]) in cards:
            c = cards[(r["proposal_id"], r["root"])]; keep[c["ordering"]].append(c)
for o, rows in keep.items():
    out = f"{pre}_{o}.jsonl.gz"
    if os.path.exists(out): raise SystemExit("refusing to overwrite " + out)
    with gzip.open(out, "wt") as h:
        for c in rows: h.write(json.dumps(c) + "\n")
    print(o, len(rows), "cards,", len({c["proposal_id"] for c in rows}), "proposals ->", out)
