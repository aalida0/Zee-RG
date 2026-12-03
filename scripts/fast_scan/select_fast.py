"""python -I scripts/fast_scan/select_fast.py MINREACH STAGE_C_DIR OUTDIR
One Stage-D-ready card file per Stage C card whose fast reach (min over tree and ep boundary) is >= MINREACH, plus OUTDIR/cards.txt ("ORDER NAME" per line) for condor.
A selection for the full-variant (L3) run, not a physics cut: all other cards stay in the archive. Refuses to overwrite cards.txt."""
import sys, gzip, json, glob, os
mn, cdir, out = float(sys.argv[1]), sys.argv[2], sys.argv[3]
os.makedirs(out + "/in", exist_ok=True)
if os.path.exists(out + "/cards.txt"): raise SystemExit("refusing to overwrite " + out + "/cards.txt")
L = []
for f in sorted(glob.glob(os.path.join(cdir, "*.jsonl.gz"))):
    for r in map(json.loads, gzip.open(f, "rt")):
        if r["reach_new"] >= mn:
            n = f"{r['ordering']}_{os.path.basename(f)[3:-9]}_{len(L)}"; gzip.open(f"{out}/in/{n}.jsonl.gz", "wt").write(json.dumps(r) + "\n"); L.append(f"{r['ordering']} {n}")
open(out + "/cards.txt", "w").write("\n".join(L) + "\n")
print(len(L), "cards,", len({json.loads(l)["proposal_id"] for n in L for l in gzip.open(f"{out}/in/{n.split()[1]}.jsonl.gz", "rt")}), "proposals")
