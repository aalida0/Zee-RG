"""Lambda_c at fixed spectrum. Usage: python3 -I gate2/plot_fixedspec.py VALIDATION_DIR SRC_VALIDATION_DIR OUT.pdf"""
import json, glob, sys, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
src = {"BP2": "1146", "BP5": "784"}; rows = []
for f in sorted(glob.glob(sys.argv[1] + "/cand_*.json")):
    r = json.load(open(f)); c = r["candidate"]
    if c["set"] != "A" or r["baseline_status"] != "PASS": continue
    L = r["tiers"]["12.0"]["central"]["log10"]
    if L is not None: rows.append((c["bp"], c["eta"][0], c["eta"][3], c["eta"][5], L))
fig, ax = plt.subplots(2, 3, figsize=(10, 5.6), sharey="row", constrained_layout=True)
for i, bp in enumerate(("BP2", "BP5")):
    b = json.load(open(f"{sys.argv[2]}/cand_{src[bp]}.json")); L0 = b["tiers"]["12.0"]["central"]["log10"]; e0 = b["candidate"]["eta"]
    A = np.array([r[1:] for r in rows if r[0] == bp])
    for j, (k, nm) in enumerate(((0, r"$\lambda_2$"), (1, r"$\lambda_9$"), (2, r"$\lambda_h$"))):
        a = ax[i, j]; a.scatter(A[:, k], A[:, 3], s=10, c="C0", alpha=.6, linewidths=0)
        a.scatter([e0[(0, 3, 5)[j]]], [L0], marker="*", s=140, c="C3", zorder=5, label="benchmark" if j == 0 else None)
        a.axhline(12, ls=":", c="k", lw=.8); a.set_xlabel(nm)
        if j == 0: a.set_ylabel(bp + r": $\log_{10}\Lambda_{\rm c}$")
ax[0, 0].legend(loc="upper right", fontsize=8)
fig.savefig(sys.argv[3]); print(len(rows), "points")
