"""Fig: Br(mu->e gamma) versus m_H - m_A at fixed couplings (illustrative; from results/corrected/dipole_interference.json)."""
import json, os, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = json.load(open(os.path.join(ROOT, 'results/corrected/dipole_interference.json')))
fig, ax = plt.subplots(figsize=(5.2, 3.6)); cols = dict(BM1='C0', BM2='C1', BP1='C2', BP3c='C3')
for n, v in d.items():
    c = sorted(v['curve_mH_minus_mA_vs_br']); ax.semilogy([a for a, b in c], [b for a, b in c], color=cols[n], label=n.replace('c', ''))
    ax.plot([v['mH_minus_mA_input']], [v['br_production']], 'o', color=cols[n], ms=5)
ax.axhline(1.5e-13, color='k', ls='--', lw=1); ax.text(-58, 1.8e-13, 'MEG II limit', fontsize=8)
ax.axhline(6e-14, color='k', ls=':', lw=1); ax.text(-58, 6.6e-14, 'MEG II design', fontsize=8)
ax.set_xlabel(r'$m_H-m_A$ [GeV] (couplings and other masses fixed)', fontsize=9); ax.set_ylabel(r'$\mathrm{Br}(\mu\to e\gamma)$', fontsize=9)
ax.set_ylim(1e-17, 1e-10); ax.set_xlim(-60, 80); ax.legend(fontsize=8, ncol=2); ax.tick_params(labelsize=8); fig.tight_layout()
out = os.path.join(ROOT, 'results/corrected/fig_interference.pdf'); fig.savefig(out); print(out)
