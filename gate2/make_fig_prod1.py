"""Figure of the prod1 campaign: LFV rates versus scale for the re-verified points (grey), the 37 finalists flagged robust by the matched-margin proxy, their matched
minimum under the effective-potential matching (results/prod1/screen_ep) and the validated witnesses BM1, BM2, BP1, BP3 (stress-inclusive minimum over the defined variants of the
validation records, hollow marker if a prescription has undefined variants).
Conventions (report v12): points are identified by the full vector x+eta; the tree scale is the fine-grid one of the screen records; a finalist whose matched boundary is unbounded at the
matching scale in every variant (no scale) is drawn at the left margin in a separate 'unbounded' category, never at an invented scale; a finalist whose tree scale collapses under the 0.9
quartic stress (C40) is joined to its stress minimum by an arrow.  Horizontal lines: present 90% CL limits and projected sensitivities as in Table 1 of the draft (MEG II 1.5e-13, MEG II design
6e-14, Belle 4.2e-8, Belle II reach 1e-9, CMS h->tau mu 1.5e-3).
Corrected-statistic version: only points that pass the corrected gate (results/prod1/reeval_corrected_all_v14.json) are drawn; BP3 is replaced by BP3c (results/corrected).
Usage: python3 gate2/make_fig_prod1.py OUT.pdf"""
import json, os, sys, glob, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); P = os.path.join(ROOT, 'results', 'prod1')
S = json.load(open(os.path.join(P, 'campaign_summary.json'))); F = json.load(open(os.path.join(P, 'campaign_finalists.json')))
key = lambda x, eta: tuple(np.round(np.concatenate([np.asarray(x, float), np.asarray(eta, float)]), 12))      # full vector x+eta, not x alone
idx = {key(v['x'], v['eta']): v for v in S['verified']}
RE = json.load(open(os.path.join(P, 'reeval_corrected_all_v14.json')))['records']                                  # re-evaluation under the corrected oblique-T statistic (gate2/reeval_archive.py)
okv = {key(r['x'], r['eta']) for r in RE if r['status_new'] == 'PASS'}
oldpass = {key(v['x'], v['eta']) for v in S['verified'] if v['status'] == 'PASS'}
assert okv <= oldpass, 'points that pass only the corrected gate exist and would be missing from the figure (%d)' % len(okv - oldpass)     # V16: checked, the corrected statistic only removes points (209 of 209 new passes were first-release passes)
V = [v for v in S['verified'] if v['status'] == 'PASS' and v['screen13'] is not None and key(v['x'], v['eta']) in okv]
_seen = set(); V = [v for v in V if not (key(v['x'], v['eta']) in _seen or _seen.add(key(v['x'], v['eta'])))]      # duplicate verification records of one point are drawn once
print('candidates drawn: %d unique points of %d corrected-gate passes (%d without a 13-variant screen are not drawn)' % (len(V), len(okv), len(okv) - len(V)), file=sys.stderr)
OBS = (('mu_e_g', r'$\mathrm{Br}(\mu\to e\gamma)$', ((1.5e-13, 'MEG II limit'), (6e-14, 'MEG II design'))),
       ('tau_mu_g', r'$\mathrm{Br}(\tau\to\mu\gamma)$', ((4.2e-8, 'Belle limit'), (1e-9, 'Belle II reach'))),
       ('h_tau_mu', r'$\mathrm{Br}(h\to\tau\mu)$', ((1.5e-3, 'CMS limit'),)))
XU = 1.0                                                                                                        # x position of the 'unbounded at matching scale' category
fin = {}
for f in glob.glob(os.path.join(P, 'screen_ep', 'validate_C*.json')) + glob.glob(os.path.join(ROOT, 'results', 'corrected', 'screen_ep', 'validate_C*.json')):   # second directory: corrected-gate passes screened after the V13 report
    n = os.path.basename(f)[9:-5]; d = json.load(open(f)); m = d['matching']['ep']; v = idx[key(F[n]['x'], F[n]['eta'])]
    clean = m['complete'] and m['n_start_fail'] == 0 and m['min_stress'] is not None and m['min_stress'] >= 10
    # no scale at all (every variant unbounded at the matching scale): separate category; a partial minimum over the defined variants is drawn as such
    if key(F[n]['x'], F[n]['eta']) not in okv: continue                                                       # fails the corrected gate: not drawn
    fin[n] = dict(tree=d['tree']['min'], ms=m['min_stress'], n_def=m['n_defined'], clean=clean, obs=v['obs'])
BP = {'BP1': 'C42'}
REF = {}                                                       # validated witnesses: stress-inclusive minimum over the defined variants of all prescriptions in the validation record
BC = json.load(open(os.path.join(ROOT, 'results', 'corrected', 'benchmarks_corrected.json')))              # V14 records (modern2026, corrected S,T,U)
def _ref(vr, obs):
    mn = [m['min_stress'] for m in vr['matching'].values() if m['min_stress'] is not None]
    return dict(ms=min(mn), partial=not (len(vr['matching']) == 7 and all(m['complete'] for m in vr['matching'].values())), obs=obs)
for n in ('BM1', 'BM2', 'BP1', 'BP3c'):
    REF[n] = _ref(json.load(open(os.path.join(ROOT, 'results', 'corrected', 'validation', 'validate_%s.json' % n))), dict(BC[n]['observables'], h_tau_mu=BC[n]['collider']['BR_h_tau_mu']))
fig, ax = plt.subplots(1, 3, figsize=(9.0, 4.3))
for a, (k, lab, lines) in zip(ax, OBS):
    a.scatter([v['screen13'] for v in V], [max(v['obs'][k], 1e-19) for v in V], s=8, c='0.75', lw=0, label='verified points')
    for yl, tl in lines: a.axhline(yl, c='0.4', lw=0.6, ls=':'); a.text(16.4, yl, tl, fontsize=9, ha='right', va='bottom', color='0.3')
    for n, r in fin.items():
        y = max(r['obs'][k], 1e-19); col = '#009E73' if r['clean'] else '#D55E00'
        if r['ms'] is None:                                                                         # no scale: category, not a number
            a.scatter([XU], [y], s=26, c=col, marker='v', lw=0, zorder=3); continue
        a.plot([r['tree'], r['ms']], [y, y], c=col, lw=0.5, alpha=0.6)
        a.scatter([r['ms']], [y], s=26, c=col, marker='o' if r['n_def'] == 13 else 'D', lw=0, zorder=3)    # diamond: minimum over a subset of the variants (some are undefined)
        a.scatter([r['tree']], [y], s=26, c=col, marker='x', lw=0.8, zorder=3)
        if r['tree'] - r['ms'] > 5: a.annotate('', (r['ms'], y), (r['tree'], y), arrowprops=dict(arrowstyle='->', color=col, lw=0.8))         # collapse under the matched stress (C39, C40)
    wit = []
    for b, r in REF.items():
        y = max(r['obs'][k], 1e-19); wit.append((b.replace('BP3c', 'BP3'), r['ms'], y))
        a.scatter([r['ms']], [y], s=140, facecolors='none' if r['partial'] else '#0072B2', edgecolors='#0072B2', marker='*', lw=0.8, zorder=4)
    a._wit = wit
    a.set_yscale('log'); a.set_xlabel(r'$\log_{10}(\Lambda/\mathrm{GeV})$', fontsize=12); a.set_ylabel(lab, fontsize=12); a.tick_params(labelsize=10.5); a.set_xlim(0.2, 16.5); a.set_xticks([XU, 4, 8, 12, 16]); a.set_xticklabels(['unb.', '4', '8', '12', '16'])
ax[0].set_ylim(1e-19, 3e-13); ax[1].set_ylim(1e-10, 5e-8); ax[2].set_ylim(1e-9, 3e-3)
for a in ax:      # V16: witness labels in a stacked column at the right with leader lines (no overlap), ordered by height
    lo, hi = np.log10(a.get_ylim()[0]), np.log10(a.get_ylim()[1]); fy = lambda y: (np.log10(y) - lo) / (hi - lo)
    W = sorted(a._wit, key=lambda t: -t[2]); mid = np.mean([fy(t[2]) for t in W]); gap = 0.085
    for i, (n, xw, yw) in enumerate(W):
        a.annotate(n, (xw, yw), xytext=(0.80, min(0.84, max(0.07, mid + (len(W) / 2 - 0.5 - i) * gap))), textcoords='axes fraction', fontsize=9.5, fontweight='bold', color='#0072B2', va='center', arrowprops=dict(arrowstyle='-', color='#0072B2', lw=0.6, shrinkA=1, shrinkB=4), zorder=5)
h = [plt.Line2D([], [], c='0.75', marker='o', ls='', ms=5, label='campaign candidates (screening scale)'),
     plt.Line2D([], [], c='#009E73', marker='x', ls='', ms=6, label='finalists, tree scale (clean)'),
     plt.Line2D([], [], c='#009E73', marker='o', ls='', ms=5, label='finalists, matched min. incl. stress'),
     plt.Line2D([], [], c='#D55E00', marker='x', ls='', ms=6, label='finalists, tree scale (not clean)'),
     plt.Line2D([], [], c='#D55E00', marker='D', ls='', ms=5, label='finalists, min. over defined variants'),
     plt.Line2D([], [], c='#D55E00', marker='v', ls='', ms=5, label='unbounded at the matching scale (no scale)'),
     plt.Line2D([], [], c='#0072B2', marker='*', ls='', ms=10, label='witnesses BM1, BM2, BP1, BP3 (hollow: variants undefined)')]
fig.legend(handles=h, loc='lower center', ncol=2, fontsize=9, frameon=False, columnspacing=1.0, handletextpad=0.3); fig.tight_layout(rect=(0, 0.2, 1, 1)); fig.savefig(sys.argv[1] if len(sys.argv) > 1 else 'fig_prod1_rates.pdf')
