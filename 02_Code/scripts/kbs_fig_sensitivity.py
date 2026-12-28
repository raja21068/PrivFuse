"""KBS-style sensitivity figure (Fed-ISIC2019, eps=1): number of peers, absent-class prior mass,
covariance estimator and projection dimension. Uses stored result files only."""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

R = Path('../04_Outputs/results')
FIG = Path('../04_Outputs/figures')
COL = {'16': '#d62728', '64': '#1f77b4'}


def site_mean(d):
    """Mean over sites within each run, then mean and std over runs (in %)."""
    g = d.groupby(['rep', 'center']).bacc.mean().groupby('rep').mean() * 100
    return g.mean(), g.std()


s = pd.read_csv(R / 'v6/ext/test/sens_biomedclip.csv')
s['budget_label'] = s.budget_label.astype(str)
s = s[s.eps == 1.0]
fig, axes = plt.subplots(1, 4, figsize=(7.2, 1.95))

# (a) number of peers
ax = axes[0]
for b in ('16', '64'):
    xs, ms, ss = [], [], []
    for q in range(1, 6):
        m, sd = site_mean(s[(s.budget_label == b) & (s.method == 'privfuse_oc') & (s.variant == f'peers={q}')])
        xs.append(q); ms.append(m); ss.append(sd)
    ax.errorbar(xs, ms, yerr=ss, marker='o', ms=3, capsize=2, lw=1, color=COL[b], label=f'PrivFuse, $n_b$={b}')
    lr, _ = site_mean(s[(s.budget_label == b) & (s.method == 'local_lr') & (s.variant == 'C=1')])
    ax.axhline(lr, color=COL[b], ls='--', lw=0.8)
ax.set_xlabel('number of peer clients', fontsize=7); ax.set_ylabel('BACC (%)', fontsize=7)
ax.set_title('(a) Number of peers', fontsize=7.5)
ax.legend(fontsize=5.5, loc='lower right')

# (b) absent-class prior mass
ax = axes[1]
for b in ('16', '64'):
    ms = []
    for v in ('absent=0.01', 'cov=lw', 'absent=0.2'):
        ms.append(site_mean(s[(s.budget_label == b) & (s.method == 'privfuse_oc') & (s.variant == v)]))
    ax.errorbar([0, 1, 2], [m for m, _ in ms], yerr=[sd for _, sd in ms], marker='o', ms=3, capsize=2, lw=1,
                color=COL[b])
ax.set_xticks([0, 1, 2]); ax.set_xticklabels(['0.01', '0.05', '0.2'], fontsize=6.5)
ax.set_xlabel('prior mass of unobserved classes', fontsize=7)
ax.set_title('(b) Unobserved-class prior', fontsize=7.5)

# (c) covariance estimator
ax = axes[2]
w = 0.38
for i, b in enumerate(('16', '64')):
    ms = [site_mean(s[(s.budget_label == b) & (s.method == 'privfuse_oc') & (s.variant == v)])
          for v in ('cov=lw', 'cov=oas', 'cov=iso')]
    ax.bar([j + (i - 0.5) * w for j in range(3)], [m for m, _ in ms], w, yerr=[sd for _, sd in ms],
           color=COL[b], alpha=0.8, capsize=2, error_kw=dict(lw=0.6))
ax.set_xticks(range(3)); ax.set_xticklabels(['Ledoit-Wolf', 'OAS', 'isotropic'], fontsize=6.5)
lo = min(p.get_height() for p in ax.patches)
ax.set_ylim(lo - 6, None)
ax.set_title('(c) Covariance estimator', fontsize=7.5)

# (d) projection dimension
ax = axes[3]
dsw = pd.read_csv(R / 'v6/final/biomedclip_dsweep.csv')
d64 = pd.read_csv(R / 'v6/final/biomedclip_d64.csv')
dd = pd.concat([dsw, d64])
dd['budget_label'] = dd.budget_label.astype(str)
dd = dd[(dd.eps == 1.0) & (dd.method == 'privfuse_oc')]
for b in ('16', '64'):
    xs, ms, ss = [], [], []
    for d in sorted(dd.d.unique()):
        sub = dd[(dd.d == d) & (dd.budget_label == b)]
        if len(sub):
            m, sd = site_mean(sub)
            xs.append(d); ms.append(m); ss.append(sd)
    ax.errorbar(xs, ms, yerr=ss, marker='o', ms=3, capsize=2, lw=1, color=COL[b])
ax.set_xscale('log', base=2); ax.set_xticks([16, 32, 64, 128]); ax.set_xticklabels(['16', '32', '64', '128'], fontsize=6.5)
ax.set_xlabel('projection dimension $d$', fontsize=7)
ax.set_title('(d) Feature dimension', fontsize=7.5)
for ax in axes:
    ax.tick_params(labelsize=6.5); ax.grid(alpha=.3)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / 'fig_sensitivity.pdf'); fig.savefig(FIG / 'fig_sensitivity.png', dpi=200)
# print values for the text
for v in ('peers=1', 'peers=5', 'cov=lw', 'cov=oas', 'cov=iso', 'absent=0.01', 'absent=0.2'):
    for b in ('16', '64'):
        print(v, b, [round(x, 2) for x in site_mean(s[(s.budget_label == b) & (s.method == 'privfuse_oc') & (s.variant == v)])])
for d in sorted(dd.d.unique()):
    for b in ('16', '64'):
        sub = dd[(dd.d == d) & (dd.budget_label == b)]
        if len(sub):
            print('d', d, b, [round(x, 2) for x in site_mean(sub)])
