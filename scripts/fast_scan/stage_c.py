"""python -I scripts/fast_scan/stage_c.py IN.jsonl.gz CHI2MAX NMAX OUT.jsonl.gz   (IN = pilot Stage A/B output; one card per root)
Runs the spectator-quartic search for cards with screen pass and chi2_acc<=CHI2MAX. Writes x, eta_new, reach before/after. Foreground, no launch of anything else."""
import sys, os, json, gzip, time
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; sys.path[:0] = [str(ROOT), str(ROOT / "gate2")]
import gate2.fast_scan.env  # noqa: F401  (frozen environment, before zee.hgmodel)
import numpy as np
from gate2.fast_scan import spectator as S
from zee import hgmodel as H
inp, chi, nmax, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), Path(sys.argv[4]); NOHB = "--no-hb" in sys.argv; NOEP = "--no-ep" in sys.argv; S.ROBUST_SM = "--no-sm" not in sys.argv
if out.exists(): raise SystemExit("refusing to overwrite " + str(out))
if not NOHB:   # HiggsTools data and strict inputs, as in stage_d; --no-hb only for machines without them
    import gate2.prescan_smoke as PS; PS.strict_inputs(json.loads(next(iter(gzip.open(inp, "rt"))))["ordering"]); S.USE_HB = True
rows = [json.loads(l) for l in gzip.open(inp, "rt")]
cards = sorted((r for r in rows if r.get("screen") in (True, "pass") and r.get("chi2_acc", 1e9) <= chi and "x" in r), key=lambda r: r["chi2_acc"])[:nmax]
n = 0; gain = []
with gzip.open(out, "wt") as g:
    for r in cards:
        t = time.process_time()
        try: dl = None if NOEP else S.ep_shift(np.array(r["x"]), np.array(r["eta"]))   # ep matching shift, once per card; objective = min(tree, ep)
        except Exception: dl = None
        xb, e, r1, r0 = S.search(r["x"], r["eta"], r["ordering"], delta=dl, seed=int(__import__("hashlib").sha256(str(r["proposal_id"]).encode()).hexdigest()[:8], 16))
        if r0 is None: continue
        # output is directly stage_d input: x/eta = new point, screen="pass", chi2_acc recomputed at the new point
        c2 = float(H.evaluate(list(xb), r["ordering"], eta=e)["chi2_acc"])
        g.write(json.dumps(dict(proposal_id=r["proposal_id"], root=r["root"], ordering=r["ordering"], channel=r["channel"], screen="pass", chi2_acc=c2, chi2_acc_old=r["chi2_acc"],
                                x=list(map(float, xb)), eta=list(map(float, e)), ep_delta=None if dl is None else list(map(float, dl)), x_old=r["x"], eta_old=r["eta"], reach_old=r0, reach_new=r1, cpu_s=time.process_time() - t)) + "\n")
        gain.append((r0, r1)); n += 1
a = np.array(gain)
print(json.dumps(dict(hb=S.USE_HB, n=n, reach_old_median=float(np.median(a[:, 0])), reach_new_median=float(np.median(a[:, 1])),
                      frac_new_ge_12=float(np.mean(a[:, 1] >= 12)), frac_new_ge_16=float(np.mean(a[:, 1] >= 16)))))
