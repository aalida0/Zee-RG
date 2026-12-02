"""Rank-normalised split R-hat, bulk and tail ESS (Vehtari et al. 2021) over the post-burn stored points of chains that share (tier, start).
Usage: python3 -I gate2/rhat_ess.py RUN_DIR OUT.json. Diagnostics of the sampler only; they certify nothing about the region."""
import json, glob, sys, math, numpy as np
from scipy.stats import rankdata, norm

def _split(x):                       # (chains, n) -> (2*chains, n//2)
    n = x.shape[1] // 2
    return np.concatenate([x[:, :n], x[:, -n:]], 0)

def _rnorm(x):
    r = rankdata(x.ravel(), method="average").reshape(x.shape)
    return norm.ppf((r - 3/8) / (x.size + 1/4))

def _rhat(x):
    m, n = x.shape; W = x.var(1, ddof=1).mean(); B = n * x.mean(1).var(ddof=1)
    return math.sqrt(((n-1)/n*W + B/n) / W) if W > 0 else float("nan")

def _ess(x):
    m, n = x.shape; xc = x - x.mean(1, keepdims=True)
    f = np.fft.rfft(xc, 2*n, axis=1); acov = np.fft.irfft(f*np.conj(f), axis=1)[:, :n] / n
    W = x.var(1, ddof=1).mean(); B = n * x.mean(1).var(ddof=1); var = (n-1)/n*W + B/n
    if var <= 0: return float("nan")
    rho = 1 - (W - acov.mean(0)) / var; rho[0] = 1.
    s = 0.; t = 0
    while t + 1 < n:
        p = rho[t] + rho[t+1]
        if p < 0: break
        s += p; t += 2
    tau = max(-1 + 2*s, 1/math.log10(m*n))   # shortcut: Geyer initial positive sequence, no monotone step; fine for diagnostics
    return m*n / tau

def diagnose(x):                     # x: (chains, n)
    x = _split(np.asarray(x, float)); z = _rnorm(x)
    q = lambda p: (x <= np.quantile(x, p)).astype(float)
    return dict(rhat=max(_rhat(z), _rhat(_rnorm(x - np.median(x, 1, keepdims=True)))), ess_bulk=_ess(z),
                ess_tail=min(_ess(q(.05)), _ess(q(.95))))

QTY = {"log10_mu_e_g": lambda p: math.log10(p["obs"]["mu_e_g"]), "log10_tau_mu_g": lambda p: math.log10(p["obs"]["tau_mu_g"]),
       "log10_h_tau_mu": lambda p: math.log10(p["obs"]["h_tau_mu"]), "log_tanb": lambda p: p["x"][11],
       "log10_MHp": lambda p: p["x"][12], "log10_M33": lambda p: p["x"][13], "chi2": lambda p: p["chi2"]}

if __name__ == "__main__":
    G = {}
    for f in sorted(glob.glob(sys.argv[1] + "/out/camp_*.json")):
        d = json.load(open(f))
        if d["complete"] and d["n_post"] > 0 and not d["climb_at_end"]:
            G.setdefault((d["logL"], d["start"]), []).append(d["points"])
    out = {}
    for (t, s), ch in sorted(G.items()):
        n = min(len(c) for c in ch)
        if len(ch) < 4 or n < 8: continue
        res = {}
        for k, q in QTY.items(): res[k] = diagnose([[q(p) for p in c[:n]] for c in ch])
        out[f"{t}/{s}"] = dict(chains=len(ch), n=n, **res)
    json.dump(out, open(sys.argv[2], "w"), indent=1)
    for t in sorted({k.split("/")[0] for k in out}):
        v = [out[k][q] for k in out if k.split("/")[0] == t for q in QTY]
        print(t, "groups", sum(k.split("/")[0] == t for k in out), "Rhat max %.2f med %.2f | ESSbulk min %.0f med %.0f | ESStail min %.0f med %.0f" % (
            max(a["rhat"] for a in v), np.median([a["rhat"] for a in v]), min(a["ess_bulk"] for a in v), np.median([a["ess_bulk"] for a in v]),
            min(a["ess_tail"] for a in v), np.median([a["ess_tail"] for a in v])))
