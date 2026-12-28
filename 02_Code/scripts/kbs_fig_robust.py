"""Main-text robustness figure (eps=1, six dataset x local-size settings; TCGA-CRC-DX on two-class sites).
(a) mean gap to the best method vs worst institution-level loss relative to Local LR;
(b) median and range of each method's rank over runs.
Reads results/kbs/mcc/robust_two.csv written by kbs_robustness.py. Run from code/."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

r = pd.read_csv('../04_Outputs/results/kbs/mcc/robust_two.csv', index_col=0)
FIG = Path('../04_Outputs/figures')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 6.5, 'axes.linewidth': 0.6, 'pdf.fonttype': 42})
INK, ACC, GREY = '#1f2933', '#c0392b', '#7b8794'
GROUP = {'Local LR': 'local', 'Local LDA': 'local', 'DPPL': 'pool', 'FedProto-DP': 'pool', 'Global-DP': 'pool',
         'Scalar-Shrink': 'other', 'Peer-Weight': 'other', 'DP-FedAvg+FT': 'other',
         'EB-Shrink': 'ours', 'EB-Shrink+OC': 'ours', 'PrivFuse': 'ours'}
COL = {'local': '#9aa5b1', 'pool': '#d68910', 'other': '#5d6d7e', 'ours': ACC}

fig, (a, b) = plt.subplots(2, 1, figsize=(3.4, 3.3), gridspec_kw={'height_ratios': [1.05, 1.0]})

# (a) average vs worst-case
q = r.drop(index='Local LR')
off = {'DPPL': (4, 2), 'FedProto-DP': (4, -6), 'Global-DP': (4, 2), 'Scalar-Shrink': (4, 3), 'Peer-Weight': (-4, 4),
       'DP-FedAvg+FT': (4, 2), 'EB-Shrink': (3, -10), 'EB-Shrink+OC': (-6, -1), 'PrivFuse': (-5, -11), 'Local LDA': (0, -9)}
ha = {'Peer-Weight': 'right', 'EB-Shrink+OC': 'right', 'PrivFuse': 'right', 'Local LDA': 'center'}
for m, row in q.iterrows():
    g = GROUP[m]
    a.scatter(row.mean_gap, row.worst_inst, s=28 if m == 'PrivFuse' else 18 if g == 'ours' else 16, color=COL[g],
              edgecolor='white', lw=0.5, zorder=3, marker='D' if m == 'PrivFuse' else 's' if g == 'ours' else 'o')
    a.annotate(m, (row.mean_gap, row.worst_inst), xytext=off.get(m, (4, 2)),
               textcoords='offset points', fontsize=5.6, ha=ha.get(m, 'left'),
               color=ACC if g == 'ours' else INK, fontweight='bold' if g == 'ours' else 'normal')
a.axhline(0, color=INK, lw=0.5)
a.set_xlabel('mean gap to best method (points; lower = better)')
a.set_ylabel('worst institution vs Local LR\n(BACC points; higher is safer)')
a.set_xlim(0, 8); a.set_ylim(-22, 2)
a.text(0.15, -21, 'high average,\nlarge tail risk', fontsize=5.4, color=COL['pool'], va='bottom')
a.text(7.9, 1.2, 'red: our estimators', fontsize=5.6, color=ACC, ha='right', va='top', fontweight='bold')
a.set_title('(a) Average performance vs worst-case harm', fontsize=7, loc='left')
for sp in ('top', 'right'):
    a.spines[sp].set_visible(False)
a.grid(alpha=0.25, lw=0.4)

# (b) rank range over runs
o = r.sort_values('rank_mean')
y = range(len(o))[::-1]
for yi, (m, row) in zip(y, o.iterrows()):
    g = GROUP[m]
    c = COL[g]
    b.plot([row.rank_lo, row.rank_hi], [yi, yi], color=c, lw=2.2 if g == 'ours' else 1.6, solid_capstyle='round')
    b.scatter(row.rank_med, yi, color='white', edgecolor=c, s=14, zorder=3, lw=1)
b.axvspan(9.5, 11.6, color='#f2d7d5', alpha=0.6, lw=0)
b.text(10.55, len(o) - 0.35, 'ranked\n10th–11th', fontsize=5.2, ha='center', va='top', color='#922b21')
b.set_yticks(list(y)); b.set_yticklabels([m + (' (ours)' if GROUP[m] == 'ours' else '') for m in o.index], fontsize=5.8)
for t, m in zip(b.get_yticklabels(), o.index):
    if GROUP[m] == 'ours':
        t.set_color(ACC); t.set_fontweight('bold')
b.set_xlim(0.5, 11.6); b.set_xticks(range(1, 12))
b.set_xlabel('rank of 11 over runs (line: range; o: median)')
b.set_title('(b) Rank stability', fontsize=7, loc='left')
for sp in ('top', 'right'):
    b.spines[sp].set_visible(False)

fig.tight_layout(pad=0.3, h_pad=0.6)
fig.savefig(FIG / 'fig_robust.pdf'); fig.savefig(FIG / 'fig_robust.png', dpi=250)
