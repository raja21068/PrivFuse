"""Main-text figure for the external validation (TCGA-STAD, eps=1): BACC gain over Local LR at each of the
institutions whose test set contains both classes, for PrivFuse and EB-Shrink+OC (the arms of H1-H3), with the pre-specified
institution-level summary (H1/H2) from v11_results.json. Error bars: +-2 standard errors over the 20 runs (run-to-run
variability for a fixed institution, not institution-level uncertainty). Stored results only. Run from code/."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path('../04_Outputs/results/v11')
F = Path('../02_Code/features/tcga_stad_biomedclip.npz')
FIG = Path('../04_Outputs/figures')
OUT = Path('../04_Outputs/tables')
B = chr(92)
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
inv = json.loads(Path(str(F) + '.inventory.json').read_text())
sites = list(inv)
two = [i for i, s in enumerate(sites) if inv[s]['test_msimut_patients'] > 0 and inv[s]['test_mss_patients'] > 0]
res = json.loads((R / 'analysis/v11_results.json').read_text())

frames = []
for fn, keep in (('v6.csv', ['local_lr', 'dppl_cosine', 'privfuse_oc']), ('eb.csv', ['eb_shrink_oc'])):
    d = pd.read_csv(R / fn); d['budget_label'] = d.budget_label.astype(str)
    frames.append(d[(d.eps == 1.0) & d.budget_label.isin(['16', '64']) & d.method.isin(keep)][['center', 'rep', 'budget_label', 'method', 'bacc']])
d = pd.concat(frames)
d = d[d.center.isin(two)]
w = d.pivot_table(index=['budget_label', 'center', 'rep'], columns='method', values='bacc') * 100
ARMS = [('privfuse_oc', 'PrivFuse', '#c0392b', 'D'), ('eb_shrink_oc', 'EB-Shrink+OC', '#e59866', 's')]

fig, axes = plt.subplots(1, 2, figsize=(3.45, 2.3), sharey=True)
mac = []
for ax, b in zip(axes, ('16', '64')):
    q = w.loc[b]
    for j, (m, lab, c, mk) in enumerate(ARMS):
        diff = (q[m] - q['local_lr']).groupby('center')
        mu, se = diff.mean(), diff.std() / np.sqrt(diff.size())
        y = np.arange(len(two)) + (j - 0.5) * 0.28
        ax.errorbar(mu.loc[two].values, y, xerr=2 * se.loc[two].values, fmt=mk, ms=3.2 if m == 'privfuse_oc' else 2.6,
                    color=c, ecolor=c, elinewidth=0.7, capsize=0, label=lab, zorder=3 if m == 'privfuse_oc' else 2)
        if m == 'privfuse_oc':
            mac.append(f'{B}newcommand{{{B}kStadPos{ {"16": "Sixteen", "64": "SixtyFour"}[b] }}}{{{int((mu > 0).sum())}}}')
            mac.append(f'{B}newcommand{{{B}kStadMax{ {"16": "Sixteen", "64": "SixtyFour"}[b] }}}{{{mu.max():.1f}}}')
    h = res['hypotheses']['H1' if b == '16' else 'H2']
    ax.axvspan(h['ci'][0], h['ci'][1], color='#c0392b', alpha=0.08, lw=0)
    ax.axvline(h['mean'], color='#c0392b', lw=0.8, ls='--')
    ax.axvline(0, color='#1f2933', lw=0.6)
    ax.set_title(f'$n_b={b}$', fontsize=7)
    ax.set_xlabel('BACC gain over Local LR (points)')
    ax.grid(axis='x', alpha=0.25, lw=0.4)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
axes[0].set_yticks(range(len(two))); axes[0].set_yticklabels([f'Site {k + 1}' for k in range(len(two))])
axes[0].invert_yaxis()
h_, l_ = axes[0].get_legend_handles_labels()
fig.tight_layout(pad=0.3, w_pad=0.6, rect=(0, 0.07, 1, 1))
fig.legend(h_, l_, fontsize=5.6, frameon=False, loc='lower center', ncol=3, handletextpad=0.3)
fig.savefig(FIG / 'fig_stad.pdf'); fig.savefig(FIG / 'fig_stad.png', dpi=250)
(OUT / 'numbers_stadfig.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac)); print('two-class sites:', [sites[i] for i in two])
print(w.groupby(['budget_label', 'center']).mean().pipe(lambda x: x.sub(x['local_lr'], axis=0)).round(1))
