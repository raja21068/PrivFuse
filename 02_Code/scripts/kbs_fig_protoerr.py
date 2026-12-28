"""Prototype-estimation error figure in the main-text style (same data and averaging as the block in kbs_fig_tsne.py;
results/kbs/mcc/protoerr_*.csv). Overwrites figures/fig_proto_error.pdf; macros are unchanged. Run from code/."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

FIG = Path('../04_Outputs/figures')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
meths = [('local', 'Local prototypes', '#9aa5b1'), ('global_dp', 'Global-DP (naive pooling)', '#d68910'),
         ('privfuse', 'PrivFuse (ours)', '#c0392b')]
fig, axes = plt.subplots(1, 3, figsize=(7.0, 1.95))
for ax, (k, title) in zip(axes, [('fi', 'Fed-ISIC2019'), ('ca', 'Camelyon17'), ('tc', 'TCGA-CRC-DX')]):
    d = pd.read_csv(f'../04_Outputs/results/kbs/mcc/protoerr_{k}.csv')
    g = d.pivot_table(index=['rep', 'center', 'budget', 'cls'], columns='method', values='err').dropna()
    s = g.groupby(['rep', 'budget']).mean()
    for j, (m, lab, col) in enumerate(meths):
        mu = s[m].groupby('budget').mean(); sd = s[m].groupby('budget').std()
        x = np.arange(2) + (j - 1) * 0.27
        ax.bar(x, mu.values, 0.26, yerr=sd.values, color=col, label=lab, capsize=1.5, error_kw=dict(lw=0.6))
        for xi, v in zip(x, mu.values):
            ax.text(xi, 0.102, f'{v:.3f}'[1:], ha='center', va='bottom', fontsize=4.8, rotation=90,
                    color='white' if m != 'local' else '#1f2933')
    ax.set_xticks([0, 1]); ax.set_xticklabels(['$n_b=16$', '$n_b=64$'])
    ax.set_title(title, fontsize=7.5); ax.grid(axis='y', alpha=.25, lw=0.4)
    ax.set_ylim(0.1, 0.26)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
axes[0].set_ylabel('prototype error')
h, l = axes[0].get_legend_handles_labels()
fig.tight_layout(pad=0.3, rect=(0, 0.1, 1, 1))
fig.legend(h, l, loc='lower center', ncol=3, frameon=False, fontsize=6.3)
fig.savefig(FIG / 'fig_proto_error.pdf'); fig.savefig(FIG / 'fig_proto_error.png', dpi=220)
print('ok')
