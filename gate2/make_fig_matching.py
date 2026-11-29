"""Fig. 1 of the paper: shift of lambda_6 between the matched and the tree-level boundary for the matching prescriptions along three heavy-mass trajectories of BM1
(u fixed, mu fixed, mu/M fixed), and the tree-level angle reconstructed from the matched quartic.  Usage: python3 gate2/make_fig_matching.py OUT.pdf"""
import sys, os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); V = 246.22; MH = 125.13
T = {'u fixed': 'matching_vs_mH_BM1', r'$\mu$ fixed': 'matching_vs_mH_BM1_fixmu', r'$\mu/M$ fixed': 'matching_vs_mH_BM1_fixmuM'}
def dl(r, k):
    v = r['modes'].get(k); return v['dl6'] if isinstance(v, dict) and 'dl6' in v else np.nan
fig, ax = plt.subplots(1, 3, figsize=(11.5, 3.5))
sty = {'full-hpole-sym': ('k', '-', 'central (full-hpole-sym)'), 'ep': ('C0', '--', 'ep'), 'full-sym': ('C3', '-.', 'full-sym'), 'full-max': ('C1', ':', 'full-max')}
for a, (nm, f) in zip(ax[:2], list(T.items())[:0] or [(None, None), (None, None)]): pass
d = json.load(open(os.path.join(ROOT, 'results', 'v2', T[r'$\mu/M$ fixed'] + '.json')))['rows']; m = np.array([r['mH'] for r in d]) / 1e3
for k, (c, ls, lb) in sty.items(): ax[0].plot(m, [abs(dl(r, k)) for r in d], color=c, ls=ls, marker='o', ms=3, label=lb)
ax[0].set_yscale('log'); ax[0].set_xscale('log'); ax[0].set_xlabel(r'$m_H$ [TeV]'); ax[0].set_ylabel(r'$|\lambda_6^{\rm matched}-\lambda_6^{\rm tree}|$'); ax[0].set_title(r'$\mu/M$ fixed', fontsize=9); ax[0].legend(fontsize=7)
for nm, f in T.items():
    d = json.load(open(os.path.join(ROOT, 'results', 'v2', f + '.json')))['rows']; ax[1].plot([r['mH'] / 1e3 for r in d], [dl(r, 'full-hpole-sym') for r in d], marker='o', ms=3, label=nm)
ax[1].set_xscale('log'); ax[1].set_xlabel(r'$m_H$ [TeV]'); ax[1].set_ylabel(r'$\delta\lambda_6$ (central prescription)'); ax[1].set_title('three trajectories', fontsize=9); ax[1].legend(fontsize=7)
d = json.load(open(os.path.join(ROOT, 'results', 'v2', T[r'$\mu/M$ fixed'] + '.json')))['rows']
tree = np.array([abs(r['cba0']) for r in d]); sh = np.array([abs(dl(r, 'full-hpole-sym') * V**2 / (r['mH']**2 - MH**2)) for r in d]); shs = np.array([abs(dl(r, 'full-sym') * V**2 / (r['mH']**2 - MH**2)) for r in d])
ax[2].loglog(m, tree, 'k-', marker='o', ms=3, label='tree level'); ax[2].loglog(m, sh, 'C2--', marker='o', ms=3, label='shift, central'); ax[2].loglog(m, shs, 'C3-.', marker='o', ms=3, label='shift, full-sym')
ax[2].set_xlabel(r'$m_H$ [TeV]'); ax[2].set_ylabel(r'$|c_{\beta-\alpha}|$ reconstructed from the quartics'); ax[2].legend(fontsize=7)
import matplotlib.ticker as mt
for a in ax:
    a.set_xticks([0.7, 1, 2, 4, 6]); a.xaxis.set_major_formatter(mt.ScalarFormatter()); a.xaxis.set_minor_formatter(mt.NullFormatter())
plt.tight_layout(); plt.savefig(sys.argv[1])
