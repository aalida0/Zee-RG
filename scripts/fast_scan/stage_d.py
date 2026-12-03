"""Stage D (bounded): real gates on pilot cards that passed the cheap screen and lie within a chi2_acc cap. Reuses gate2/prescan_smoke.evaluate unchanged
(restricted baseline incl. HiggsTools+vacuum, fixed-order LFV, central complex RG, 'default' variant only) and records per-component CPU time.
Usage: python -I scripts/fast_scan/stage_d.py ORDERING IN.jsonl.gz CHI2MAX NMAX OUT.jsonl.gz [--no-collider] [--schemes=tree,ep,...] [--full]   (L2 default: tree only; --no-collider: sandbox tests only)
Results are conditional and scope-labelled; nothing here is a physical pass."""
import os, sys, gzip, json, time
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))); sys.path[:0] = [ROOT]
import gate2.fast_scan.env
import numpy as np
import gate2.prescan_smoke as S
import gate2.lfv_supplement as SUPP

def timed(mod, name, acc):
    f = getattr(mod, name)
    def w(*a, **k):
        t = time.process_time()
        try: return f(*a, **k)
        finally: acc[name] = acc.get(name, 0.0) + time.process_time() - t
    setattr(mod, name, w)

def main(order, inp, cmax, nmax, out, nocol=False, schemes=("tree",), full=False):
    S.W.SCHEMES = tuple(schemes)
    if os.path.exists(out): sys.exit("refusing to overwrite " + out)
    if not nocol: S.strict_inputs(order)
    acc = {}
    if nocol:
        orig = S.AC.accept; S.AC.accept = lambda *a, **k: orig(*a, **dict(k, collider=False))
    timed(S.AC, "accept", acc); timed(S.LF, "fixed_order_observables", acc); timed(S.W, "variant", acc)
    cards = [r for r in (json.loads(l) for l in gzip.open(inp, "rt")) if r.get("screen") == "pass" and r["chi2_acc"] <= cmax]
    cards = sorted(cards, key=lambda r: r["chi2_acc"])[:nmax]; res = []
    for r in cards:
        acc.clear(); t = time.process_time(); rec = dict(proposal_id=r["proposal_id"], root=r["root"], channel=r["channel"], chi2_acc_stageB=r["chi2_acc"])
        try:
            x, eta = np.array(r["x"]), np.array(r["eta"])
            b0 = S.AC.accept(x, eta, None, collider=not nocol, n_vac=40, stop_early=False, ordering=order, scope="restricted")   # cheapest gate first (~2 s)
            if b0.get("status") == "FAIL":                      # definite baseline failure: skip the ~12 s LFV evaluation and the RG; the card stays in the table as such
                rec.update(baseline_status="FAIL", failed_cuts=b0.get("failed_cuts"), chi2_acc=b0.get("chi2"), skipped="lfv_rg_after_baseline_fail")
                rec["cpu_s"] = dict(total=time.process_time() - t, **acc); res.append(rec); continue
            _acc = S.AC.accept; S.AC.accept = lambda *a_, **k_: b0           # evaluate() repeats the baseline: hand it the result already computed
            try: e = S.evaluate(order, x, eta, full_variants=full, n_vac=40)
            finally: S.AC.accept = _acc
            b = e["baseline"]; a = e["rg_assessment"]
            rec.update(baseline_status=b.get("status"), failed_cuts=b.get("failed_cuts"), chi2_acc=b.get("chi2"), included_lfv=e["included_screen_status"],
                       lfv_overall=e["lfv"]["overall"], rg_assessment=a, rg_variants={k: {f: v.get(f) for f in ("status", "log10", "reason", "boundary_bfb", "boundary_unitarity", "max_abs_delta", "match_resid", "Q")} for k, v in e["rg_variants"].items()},
                       rg_controls=e["rg_controls"])
            try: rec["lfv_supp"] = SUPP.supplemental(x, eta, e["lfv"])          # conditional tau subsets; never changes lfv_overall
            except Exception as ex2: rec["lfv_supp"] = dict(error=repr(ex2)[:150])
        except Exception as ex: rec["error"] = repr(ex)[:200]
        rec["cpu_s"] = dict(total=time.process_time() - t, **acc); res.append(rec)
    with gzip.open(out + ".tmp", "wt") as f:
        for r in res: f.write(json.dumps(r, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)) + "\n")
    os.replace(out + ".tmp", out)
    tot = np.array([r["cpu_s"]["total"] for r in res] or [0.0]); n_err = sum("error" in r for r in res)
    comp = {k: round(float(np.mean([r["cpu_s"].get(k, 0.0) for r in res] or [0])), 3) for k in ("accept", "fixed_order_observables", "variant")}
    print(json.dumps(dict(order=order, cards=len(res), errors=n_err, mean_cpu_s=round(float(tot.mean()), 2), p90_cpu_s=round(float(np.percentile(tot, 90)), 2), mean_component_s=comp,
                          baseline={k: sum(r.get("baseline_status") == k for r in res) for k in set(r.get("baseline_status") for r in res)},
                          failed_cuts=dict(__import__("collections").Counter(c for r in res for c in (r.get("failed_cuts") or [])))), indent=1))

if __name__ == "__main__":
    a = [x for x in sys.argv[1:] if not x.startswith("--")]; sch = next((x.split("=")[1] for x in sys.argv if x.startswith("--schemes=")), "tree").split(",")
    full = "--full" in sys.argv    # all 3 schemes x 6 variants = 18 RG runs per card (L3)
    main(a[0], a[1], float(a[2]), int(a[3]), a[4], "--no-collider" in sys.argv, ("tree", "ep", "full-hpole-sym") if full else sch, full)
