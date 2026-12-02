"""Benchmark points from a validated batch: cross-checked PASS at the 1e12 tier (central matching), chosen by stated, mechanical criteria.
Usage: python3 -I gate2/select_benchmarks.py VALIDATION_DIR OUT.json
Criteria (each a different corner of the validated set, ties broken by the lowest candidate index):
 BP1 largest Br(mu->e gamma); BP2 largest Br(h->tau mu); BP3 largest consistency scale; BP4 smallest Br(mu->e gamma);
 BP5 the baseline-archive point nearest the median of log10(Br(mu->e gamma)) among baseline-archive witnesses (unbiased sampling)."""
import json, glob, sys, numpy as np

def load(vdir):
    R = []
    for f in sorted(glob.glob(f"{vdir}/cand_*.json")):
        v = json.load(open(f)); t = v["tiers"]["12.0"]
        if t["classification"] == "CROSS_CHECKED" and t["central"]["status"] == "PASS":
            c = v["candidate"]; x = c["x"]; o = v["baseline"]["obs"]
            col = v["baseline"]["collider"]
            R.append(dict(cand=f.split("cand_")[1][:-5], sampling=c.get("sampling"), lam=t["central"]["log10"], screen=c["screen"], x=x, eta=c["eta"],
                          tb=float(np.exp(x[11])), MHp=10**x[12], M33=10**x[13], m1=v["baseline"]["sc"]["m1"], m2=v["baseline"]["sc"]["m2"], u=x[14], lam3=x[15], lam5=x[16], lam6=x[17],
                          meg=o["mu_e_g"], tmg=o["tau_mu_g"], htm=col["BR_h_tau_mu"], Gamma_h=col["Gamma_h"],
                          higgs_width_convention="HiggsTools model total width", mu3e=v["lfv_included"]["mu_3e"], crau=v["lfv_included"]["CR_Au"],
                          dchi2=v["baseline"].get("dchi2")))
    return R

def pick(R):
    key = lambda f, sign: min(R, key=lambda r: (sign*f(r), r["cand"]))
    B = {"BP1_max_mueg": key(lambda r: r["meg"], -1), "BP2_max_htaumu": key(lambda r: r["htm"], -1),
         "BP3_max_scale": key(lambda r: r["lam"], -1), "BP4_min_mueg": key(lambda r: r["meg"], 1)}
    base = [r for r in R if r["sampling"] == "baseline_archive"]
    if base:
        med = np.median([np.log10(r["meg"]) for r in base])
        B["BP5_baseline_median"] = min(base, key=lambda r: (abs(np.log10(r["meg"]) - med), r["cand"]))
    return B

if __name__ == "__main__":
    R = load(sys.argv[1]); B = pick(R)
    json.dump(dict(n_witnesses=len(R), criteria=__doc__, benchmarks=B), open(sys.argv[2], "w"), indent=1, default=float)
    for k, r in B.items():
        print(k, r["cand"], r["sampling"][:4], "lam=%.2f m1=%.0f m2=%.0f tb=%.3f meg=%.2e tmg=%.2e htm=%.2e" % (r["lam"], r["m1"], r["m2"], r["tb"], r["meg"], r["tmg"], r["htm"]))
