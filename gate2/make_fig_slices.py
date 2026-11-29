"""Figure of the one-parameter slices (results/corrected/physics_slices.json) -> figures/fig_slices.pdf"""
import sys, json, os, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); out = sys.argv[1]
R = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'physics_slices.json'))); lim = R['__meta__']['chi2_limit']
sty = {'BM1': ('#1b6ca8', 'o', 'BM1'), 'BP3c': ('#c4501b', 's', 'BP3')}
fig, ax = plt.subplots(2, 2, figsize=(7.0, 5.4)); a = ax.ravel()
def draw(k, par, key, scale=None):
    for n, (c, m, lab) in sty.items():
        rs = [r for r in R[n][par] if key != 'log10Lambda' or r['log10Lambda'] > 0]
        d = np.array([r['delta'] for r in rs]); y = np.array([r[key] for r in rs]); ok = np.array([r['chi2'] <= lim for r in rs])
        a[k].plot(d, y, '-', color=c, lw=0.8, alpha=0.6); a[k].plot(d[ok], y[ok], m, color=c, ms=3.5, label=lab); a[k].plot(d[~ok], y[~ok], m, mfc='none', color=c, ms=3.5)
draw(0, 'lambda5', 'mu_e_g'); a[0].set_yscale('log'); a[0].axhline(1.5e-13, color='k', ls='--', lw=0.7); a[0].axhline(6e-14, color='k', ls=':', lw=0.7); a[0].set_ylim(1e-17, 1e-12)
a[0].set_xlabel(r'$\delta\lambda_5$'); a[0].set_ylabel(r'${\rm Br}(\mu\to e\gamma)$'); a[0].set_title('(a) $\\lambda_5$: $H$--$A$ splitting', fontsize=9); a[0].legend(fontsize=7, loc='lower right')
draw(1, 'lambda6', 'h_tau_mu'); a[1].set_yscale('log'); a[1].set_xlabel(r'$\delta\lambda_6$'); a[1].set_ylabel(r'${\rm Br}(h\to\tau\mu)$'); a[1].set_title('(b) $\\lambda_6$: $c_{\\beta-\\alpha}$', fontsize=9)
draw(2, 'lambda3', 'log10Lambda'); a[2].set_xlabel(r'$\delta\lambda_3$'); a[2].set_ylabel(r'$\log_{10}(\Lambda/{\rm GeV})$, default variant'); a[2].set_title('(c) $\\lambda_3$: cutoff only', fontsize=9)
draw(3, 'lambda6', 'log10Lambda'); a[3].set_xlabel(r'$\delta\lambda_6$'); a[3].set_ylabel(r'$\log_{10}(\Lambda/{\rm GeV})$, default variant'); a[3].set_title('(d) $\\lambda_6$: cutoff', fontsize=9)
for x in a: x.tick_params(labelsize=8); x.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(out); print('wrote', out)
