"""Conservative size estimates of the LFV amplitudes omitted from zee.lfv_full (Higgs penguin, S^(N) overlap).

Assumptions (all stated in the output, none is a computed bound):
 A1 loop-induced scalar vertex g(mu->e S) <= m_loop_flip/(16 pi^2) * sum_{k,n} |L^k_{mu n}||L^k_{n e}| * c / M_k, c = YMAX (dimensionless
    scalar-vertex bound, 4 pi = perturbative unitarity), loop function <= 1, chirality flip |m_n/M_k| <= 1 (so factor 1).
 A2 four-fermion scalar coefficient C_S^f = g m_f /(v m_h^2) (SM-like h coupling to f), chiralities all set to |g|.
 A3 nucleon: C_S^N = g f_N m_N/(v m_h^2), f_N <= 0.5; overlap S^(N) bounded by the vector overlap V^(N) of zee.lfv_full.NUC.
 A4 amplitudes add by the triangle inequality: sqrt(X_total) <= sqrt(X_included) + sqrt(X_omitted).
 Goldstone/gauge loops (m_l/v) and the f-channel (|f|~1e-6) are not estimated here (reported UNRESOLVED-by-estimate only as parametric)."""
import json, sys, numpy as np
from zee import hgmodel as H, lfv_full as L, mu3e as M3

YMAX = 4*np.pi; V = 246.22; MHIGGS = 125.25; MN = 0.938; FN = 0.5
LIM = {"mu_3e": 1.0e-12, "CR_Au": 7.0e-13}
SAFETY = 1.0     # PASS only if the triangle-bounded total stays below SAFETY*limit


def scalar_vertex(x):
    sc = H.scalar_sector(x); f, Y = H.unpack(x)
    Lam, Dd = H.lepton_couplings(Y, sc)
    mass = {"h": H.MH, "H": sc["mH"], "A": sc["mA"]}
    g = 0.0
    for k in L.NEUT:
        for n in range(3):
            g += abs(Lam[k][1, n])*abs(Lam[k][0, n])
    # sum over internal leptons n; scale 1/(16 pi^2), vertex bound YMAX, chirality-flip ratio <= 1
    return YMAX*g/(16*np.pi**2)


def estimate(x, eta, lfv_inc):
    g = scalar_vertex(x)
    # mu -> 3e: scalar operator with the electron Yukawa
    CSe = g*float(L.M[0])/(V*MHIGGS**2)
    CS = {(a, b): CSe for a in "LR" for b in "LR"}
    Z = {k: 0j for k in "LR" for _ in [0]}
    ZV = {(a, b): 0j for a in "LR" for b in "LR"}
    br_om = M3.br(ZV, CS)
    # conversion: scalar nucleon coupling bounded by vector overlap
    nu = L.NUC["Au"]; tot = 0.0
    CN = g*FN*MN/(V*MHIGGS**2)
    gt = (np.sqrt(2)/L.GF)*CN
    amp = abs(gt)*(nu["V"][0] + nu["V"][1])
    cr_om = 2*2*L.GF**2*float(L.M[1])**5/nu["cap"]*amp**2
    out = {}
    for key, om in (("mu_3e", br_om), ("CR_Au", cr_om)):
        inc = lfv_inc[key]
        tot = (np.sqrt(inc) + np.sqrt(om))**2
        out[key] = dict(included=inc, omitted_est=om, triangle_total=tot, limit=LIM[key],
                        ratio_omitted_to_included=float(np.sqrt(om/inc)) if inc > 0 else None,
                        estimate_below_limit=bool(tot < SAFETY*LIM[key]), status="UNRESOLVED")
    out["g_scalar_vertex_bound"] = g
    out["status"] = "UNRESOLVED"
    out["reason"] = "Parametric estimates do not bound the omitted amplitudes"
    return out


def main(vdir, ids, outp):
    res = {}
    for i in ids:
        d = json.load(open(f"{vdir}/cand_{i:03d}.json"))
        res[f"cand_{i:03d}"] = estimate(np.array(d["candidate"]["x"]), d["candidate"].get("eta"), d["lfv_included"])
    res["_assumptions"] = __doc__
    json.dump(res, open(outp, "w"), indent=1, default=float)
    for k, v in res.items():
        if k.startswith("cand"):
            print(k, v["status"], "g=%.2e" % v["g_scalar_vertex_bound"],
                  "mu3e om/inc=%.1e" % v["mu_3e"]["ratio_omitted_to_included"], "CR om/inc=%.1e" % v["CR_Au"]["ratio_omitted_to_included"],
                  "tot3e=%.2e totCR=%.2e" % (v["mu_3e"]["triangle_total"], v["CR_Au"]["triangle_total"]))

if __name__ == "__main__":
    main(sys.argv[1], [int(a) for a in sys.argv[3:]] if len(sys.argv) > 3 else [48, 57, 58, 64, 65, 72, 73], sys.argv[2])
