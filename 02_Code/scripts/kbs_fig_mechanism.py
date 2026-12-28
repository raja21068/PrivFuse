"""Main-text figure 'why the weighting form adds little': (a) oracle vs feasible fusion in the simulation,
(b) the same against covariance anisotropy, (c) sharing vs covariance attribution on the three benchmarks.
Reads only stored results (results/v7/sim/*.csv, results/v7/analysis/v8_attribution.json). Run from code/."""
import glob
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

SIM = Path('../04_Outputs/results/v7/sim')
ATT = Path('../04_Outputs/results/v7/analysis/v8_attribution.json')
FIG = Path('../04_Outputs/figures')
OUT = Path('../04_Outputs/tables')
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 7, 'axes.linewidth': 0.6,
                     'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'pdf.fonttype': 42})
INK, MUTED, ACC, ORA, SCA = '#1f2933', '#9aa5b1', '#c0392b', '#2e7d32', '#7b8794'

d = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(SIM / 'sim_shard*.csv')))])
s = d[d['shift'] > 0]
tab = s.groupby(['method', 'struct']).rel_risk.mean().unstack()
ncells = int(d.groupby(['kappa', 'shift', 'theta', 'phi', 'n', 'N', 'eps', 'struct']).ngroups)

fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.05), gridspec_kw={'width_ratios': [1.3, 1.0, 1.0]})

# (a) mean relative risk over all shifted cells
ax = axes[0]
rows = [('oracle_spectral', 'Direction-wise oracle', ORA), ('spectral_trueSigma_shared', 'Direction-wise, shift\ndirection known', '#66bb6a'),
        ('oracle_scalar', 'Scalar oracle', '#a3be8c'), ('spectral_lw', 'Direction-wise, feasible\n(PrivFuse)', ACC),
        ('scalar_dp', 'Scalar plug-in', SCA)]
y = np.arange(len(rows))[::-1]
for yi, (m, lab, c) in zip(y, rows):
    ax.barh(yi + 0.19, tab.loc[m, 'shared'], 0.36, color=c, edgecolor='none')
    ax.barh(yi - 0.19, tab.loc[m, 'random'], 0.36, color=c, edgecolor='none', alpha=0.45)
    ax.text(tab.loc[m, 'shared'] + 0.015, yi + 0.19, f"{tab.loc[m, 'shared']:.2f}", va='center', fontsize=6)
    ax.text(tab.loc[m, 'random'] + 0.015, yi - 0.19, f"{tab.loc[m, 'random']:.2f}", va='center', fontsize=6, color=MUTED)
ax.set_yticks(y); ax.set_yticklabels([r[1] for r in rows], fontsize=6.3)
ax.set_xlim(0, 0.8); ax.set_xlabel('prototype risk relative to local mean')
from matplotlib.patches import Patch
ax.legend(handles=[Patch(color=INK), Patch(color=INK, alpha=0.35)], labels=['shared shift', 'class-specific shift'],
          fontsize=5.6, frameon=False, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2, handlelength=1.0)
ax.set_title('(a) Oracle vs feasible (simulation)', fontsize=7.5, loc='left')
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)

# (b) relative risk vs anisotropy, shared shift along the top eigenvector
ax = axes[1]
q = d[(d.struct == 'shared') & (d.theta == 0) & (d['shift'] == 0.1) & (d.n == 16) & (d.N == 2000) & (d.eps == 1.0) & (d.phi == 0)]
for m, lab, c, ls in (('scalar_dp', 'Scalar plug-in', SCA, '-'), ('spectral_lw', 'PrivFuse (feasible)', ACC, '-'),
                      ('oracle_scalar', 'Scalar oracle', '#a3be8c', '--'), ('oracle_spectral', 'Direction-wise oracle', ORA, '--')):
    r = q[q.method == m].groupby('kappa').rel_risk.mean()
    ax.plot(r.index, r.values, marker='o', ms=2.5, lw=1.1, color=c, ls=ls, label=lab)
ax.set_xscale('log'); ax.set_ylim(0, 0.72); ax.set_xlabel(r'covariance anisotropy $\kappa$')
ax.set_ylabel('relative risk')
ax.set_title('(b) Gap vs anisotropy', fontsize=7.5, loc='left')
ax.legend(fontsize=5.6, frameon=False, loc='center left', bbox_to_anchor=(0.0, 0.42), handlelength=1.6)
ax.grid(alpha=0.25, lw=0.4)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)

# (c) Shapley attribution of the change local/LW -> fused/isotropic, n_b = 64
ax = axes[2]
A = json.loads(ATT.read_text())
ds = [('FI_64', 'Fed-ISIC\n2019'), ('CA_64', 'Camelyon\n17'), ('TC_64', 'TCGA-CRC\n(all sites)')]
x = np.arange(len(ds))
for off, key, lab, c in ((-0.18, 'ShapFus', 'sharing (fused prototypes)', ACC), (0.18, 'ShapCov', 'isotropic covariance', SCA)):
    v = np.array([A[k]['effects'][key] for k, _ in ds]) * 100
    ax.bar(x + off, v[:, 0], 0.34, color=c, label=lab)
    ax.errorbar(x + off, v[:, 0], yerr=[v[:, 0] - v[:, 1], v[:, 2] - v[:, 0]], fmt='none', ecolor=INK, elinewidth=0.6, capsize=1.5)
ax.axhline(0, color=INK, lw=0.6)
ax.set_xticks(x); ax.set_xticklabels([l for _, l in ds], fontsize=6.3)
ax.set_ylabel('BACC contribution (points)')
ax.set_title(r'(c) Sharing vs covariance', fontsize=7.5, loc='left')
ax.set_ylim(-4.5, 9.5)
ax.legend(fontsize=5.6, frameon=False, loc='upper right', ncol=1)
for sp in ('top', 'right'):
    ax.spines[sp].set_visible(False)

fig.tight_layout(pad=0.3, w_pad=0.8)
fig.savefig(FIG / 'fig_mechanism.pdf'); fig.savefig(FIG / 'fig_mechanism.png', dpi=220)
B = chr(92)
mac = [f'{B}newcommand{{{B}kSimCells}}{{{ncells}}}']
for m, t in (('oracle_spectral', 'OrSp'), ('oracle_scalar', 'OrSc'), ('spectral_lw', 'PF'), ('scalar_dp', 'Sc'),
             ('spectral_trueSigma_shared', 'Known')):
    for st in ('shared', 'random'):
        mac.append(f'{B}newcommand{{{B}kSim{t}{st.capitalize()}}}{{{tab.loc[m, st]:.2f}}}')
fi = A['FI_64']
for k, t in (('loc_lw', 'LocLW'), ('loc_iso', 'LocIso'), ('fus_lw', 'FusLW'), ('fus_iso', 'FusIso'), ('lr', 'LR')):
    mac.append(f'{B}newcommand{{{B}kAt{t}}}{{{fi["means"][k] * 100:.1f}}}')
for dk, t in (('FI_64', 'FI'), ('CA_64', 'CA'), ('TC_64', 'TC')):
    for e, et in (('ShapFus', 'Fus'), ('ShapCov', 'Cov')):
        v = A[dk]['effects'][e]
        mac.append(f'{B}newcommand{{{B}kAt{t}{et}}}{{{v[0] * 100:+.1f}}}')
        mac.append(f'{B}newcommand{{{B}kAt{t}{et}Lo}}{{{v[1] * 100:+.1f}}}')
        mac.append(f'{B}newcommand{{{B}kAt{t}{et}Hi}}{{{v[2] * 100:+.1f}}}')
(OUT / 'numbers_mech.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac))
