"""Three-panel figure of the cross-checked 1e12 witnesses. Usage: python3 -I gate2/plot_batch.py VALIDATION_DIR OUT.pdf"""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R = []
for f in sorted(glob.glob(sys.argv[1] + "/cand_*.json")):
    v = json.load(open(f)); t = v["tiers"]["12.0"]
    if t["classification"] == "CROSS_CHECKED" and t["central"]["status"] == "PASS":
        c = v["candidate"]; x = c["x"]; o = v["baseline"]["obs"]
        sc = v["baseline"]["sc"]
        R.append((sc["m1"], np.exp(x[11]), sc["m2"], o["mu_e_g"], o["tau_mu_g"], v["baseline"]["collider"]["BR_h_tau_mu"], t["central"]["log10"], c["sampling"] == "baseline_archive"))
A = np.array(R, float); arch = A[:, 7] > 0
fig, ax = plt.subplots(1, 3, figsize=(12, 3.6), constrained_layout=True)
for a, (xi, yi, xl, yl, lim) in zip(ax, [(0, 3, r"$m_{H_1^\pm}$ [GeV]", r"Br($\mu\to e\gamma$)", 1.5e-13),
                                         (1, 4, r"$\tan\beta$", r"Br($\tau\to\mu\gamma$)", 4.2e-8),
                                         (2, 5, r"$m_{H_2^\pm}$ [GeV]", r"Br($h\to\tau\mu$)", None)]):
    s = a.scatter(A[~arch, xi], A[~arch, yi], c=A[~arch, 6], s=8, cmap="viridis", vmin=12, vmax=16, alpha=.6, linewidths=0)
    a.scatter(A[arch, xi], A[arch, yi], c=A[arch, 6], s=36, cmap="viridis", vmin=12, vmax=16, edgecolors="k", linewidths=.8)
    a.set_yscale("log"); a.set_xlabel(xl); a.set_ylabel(yl)
    if xi != 1: a.set_xscale("log")
    if lim: a.axhline(lim, ls="--", c="k", lw=.8)
fig.colorbar(s, ax=ax, label=r"$\log_{10}(\Lambda_{\rm c}/{\rm GeV})$ (cut of the flow at 16)")
fig.savefig(sys.argv[2]); print(len(A), "points,", int(arch.sum()), "archive")
