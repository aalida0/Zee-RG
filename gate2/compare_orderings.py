"""Compare two V7 pilot archives, not evidence for a statistical ordering preference."""
import argparse, json, math
from pathlib import Path
from scan_order import check_order


def load(p):
    return json.loads(p.read_text())


def compare(no, io):
    runs={"NO":Path(no),"IO":Path(io)}
    refs={k:load(p/"reference.json") for k,p in runs.items()}
    for k,r in refs.items():
        check_order(r,k)
        if r["status"]!="FEASIBLE_REFERENCE": raise ValueError("Missing feasible reference")
    if refs["NO"]["commit"]!=refs["IO"]["commit"] or refs["NO"]["inputs"]!=refs["IO"]["inputs"]:
        raise ValueError("Use identical code and input configuration")
    best={k:r["best"]["chi2"] for k,r in refs.items()}
    records={}
    for k,p in runs.items():
        rr=[load(f) for f in sorted((p/"validation").glob("cand_*.json"))]
        for r in rr:
            check_order(r,k)
            if r["commit"]!=refs[k]["commit"]: raise ValueError("Mixed validation commit")
        valid=[r for r in rr if r["baseline_status"]=="PASS"]
        best[k]=min([best[k]]+[r["baseline"]["chi2"] for r in valid])
        records[k]=valid
    common=min(best.values())
    out=dict(best_feasible_objective=best, delta_IO_minus_NO=best["IO"]-best["NO"],
             common_reference=common, scope="Finite pilot archive, objective differences not ordering significance",
             orderings={})
    for k,rr in records.items():
        rows=[]
        for r in rr:
            c=r["baseline"]["chi2"]
            rows.append(dict(delta_within_ordering=c-best[k],delta_common=c-common,
                sum_m=r["baseline"]["obs"]["sum_m"],
                m_ee=r["baseline"]["obs"]["m_ee"],
                lfvs={a:r["baseline"]["obs"][a] for a in ("mu_e_g","tau_mu_g","tau_e_g","h_tau_mu")},
                tiers=r["tiers"],headline_status=r["headline_status"]))
        out["orderings"][k]=dict(n_baseline=len(rows),records=rows)
    return out


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("no");p.add_argument("io");p.add_argument("output")
    a=p.parse_args()
    Path(a.output).write_text(json.dumps(compare(a.no,a.io),indent=2,allow_nan=False)+"\n")
