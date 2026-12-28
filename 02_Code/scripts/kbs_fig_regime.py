"""Main-text operating-regime heatmap: BACC gain over Local LR (points, institution-averaged) of PrivFuse and of
naive private pooling (Global-DP) over local sample size x privacy budget, for the three benchmarks.
Source: the stored v7 test grid (results/v7/test/*.csv), whose 'pf_lw_prop' arm is identical to PrivFuse in the
main tables (checked below at eps=1). TCGA-CRC-DX: institutions whose test set contains both classes. Run from code/."""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
R = Path('../04_Outputs/results')
FIG = Path('../04_Outputs/figures')
OUT = Path('../04_Outputs/tables')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'pdf.fonttype': 42})
B = chr(92)
two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
ORDER = ['16', '32', '64', '128', '256', 'all']
EPS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0, float('inf')]
DS = [('FI', 'fedisic_biomedclip.csv', 'fi_v6.csv', 'Fed-ISIC2019'), ('CA', 'camelyon.csv', 'ca_v6.csv', 'Camelyon17'),
      ('TC', 'tcga.csv', 'tc_v6.csv', f'TCGA-CRC-DX ({len(two)} sites)')]
ARMS = [('pf_lw_prop', 'PrivFuse'), ('dp_global_lda', 'Global-DP (naive pooling)')]

G, H = {}, {}
for key, fn, main, _ in DS:
    d = pd.read_csv(R / 'v7/test' / fn); d['budget_label'] = d.budget_label.astype(str)
    if key == 'TC':
        d = d[d.center.isin(two)]
    cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
    # consistency check with the main-table source at eps = 1
    m = pd.read_csv(R / 'kbs/mcc' / main); m['budget_label'] = m.budget_label.astype(str)
    if key == 'TC':
        m = m[m.center.isin(two)]
    for b in ('16', '64'):
        a = cm.loc[(1.0, b), 'pf_lw_prop'].mean()
        c = m[(m.budget_label == b) & (m.method == 'privfuse_oc')].groupby('center').bacc.mean().mean()
        assert abs(a - c) < 1e-9, (key, b, a, c)
    for arm, _ in ARMS:
        diff = (cm[arm] - cm['local_lr'])
        G[(key, arm)] = (diff.groupby(['eps', 'budget_label']).mean() * 100).unstack()[ORDER].reindex(EPS)
        H[(key, arm)] = ((diff < 0).groupby(['eps', 'budget_label']).mean() * 100).unstack()[ORDER].reindex(EPS)

fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.55), sharex=True, sharey=True)
lim = 15
for j, (key, _, _, title) in enumerate(DS):
    for i, (arm, aname) in enumerate(ARMS):
        ax = axes[i, j]
        g = G[(key, arm)].values
        im = ax.imshow(np.clip(g, -lim, lim), cmap='RdBu', vmin=-lim, vmax=lim, aspect='auto', origin='lower')
        for (r, c), v in np.ndenumerate(g):
            ax.text(c, r, f'{v:+.1f}' if abs(v) < 9.95 else f'{v:+.0f}', ha='center', va='center', fontsize=5.2,
                    color='white' if abs(v) > 0.6 * lim else '#1f2933')
        ax.set_xticks(range(len(ORDER))); ax.set_xticklabels(ORDER, fontsize=6)
        ax.set_yticks(range(len(EPS))); ax.set_yticklabels(['0.25', '0.5', '1', '2', '4', '8', r'$\infty$'], fontsize=6)
        if i == 0:
            ax.set_title(title, fontsize=7.5)
        if i == 1:
            ax.set_xlabel('local samples $n_b$', fontsize=6.5)
        if j == 0:
            ax.set_ylabel(aname + '\n' + r'privacy budget $\varepsilon$', fontsize=6.5)
        ax.tick_params(length=2)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.015)
cb.set_label('BACC gain over Local LR (points)', fontsize=6.5); cb.ax.tick_params(labelsize=6)
fig.savefig(FIG / 'fig_regime.pdf', bbox_inches='tight', pad_inches=0.02)
fig.savefig(FIG / 'fig_regime.png', dpi=220, bbox_inches='tight', pad_inches=0.02)

mac = []
for key, *_ in DS:
    for arm, t in (('pf_lw_prop', 'PF'), ('dp_global_lda', 'GD')):
        g = G[(key, arm)]
        fin = g.drop(index=float('inf'))
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}Pos}}{{{int((fin > 0).values.sum())}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}Cells}}{{{fin.size}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}Neg}}{{{int((fin < 0).values.sum())}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}AbsMin}}{{{abs(fin.values.min()):.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}Min}}{{{fin.values.min():.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}Max}}{{{fin.values.max():.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}SixteenOne}}{{{g.loc[1.0, "16"]:.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}AllOne}}{{{g.loc[1.0, "all"]:.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}SixteenInf}}{{{g.loc[float("inf"), "16"]:.1f}}}')
        mac.append(f'{B}newcommand{{{B}kReg{key}{t}SixteenHalf}}{{{g.loc[0.5, "16"]:.1f}}}')
(OUT / 'numbers_regime.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac))
for k, v in G.items():
    print(k); print(v.round(1).to_string())
