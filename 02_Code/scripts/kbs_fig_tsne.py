"""KBS-style figures.
(1) fig_tsne.pdf: t-SNE of the (projected, d=64) BiomedCLIP features of Fed-ISIC2019 and Camelyon17 training
    images, coloured by site and by class, to visualise feature heterogeneity. Random subsample, fixed seed.
(2) fig_proto_error.pdf: prototype estimation error ||mu_hat_k - mu_k^test|| of Local, Global-DP and PrivFuse
    prototypes (eps=1), averaged over the same (run, client, class) cells for all methods; from kbs_proto_error.py."""
import importlib.util
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('runner', HERE.parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
FIG = Path('../04_Outputs/figures')
TAB = plt.get_cmap('tab10').colors


def embed(path, n, seed=0):
    z = np.load(path)
    X = R.project(z['x'], 64)
    tr = np.where(~z['official_test'])[0]
    idx = np.random.default_rng(seed).choice(tr, min(n, len(tr)), replace=False)
    emb = TSNE(n_components=2, perplexity=40, init='pca', random_state=seed).fit_transform(X[idx])
    return emb, z['center'][idx], z['y'][idx]


fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.15))
e, cen, y = embed('../02_Code/features/fedisic_biomedclip.npz', 4000)
for i, c in enumerate(sorted(np.unique(cen))):
    m = cen == c
    axes[0].scatter(e[m, 0], e[m, 1], s=1.5, color=TAB[i], lw=0, label='ABCDEF'[i])
axes[0].set_title('(a) Fed-ISIC2019 by center', fontsize=7)
axes[0].legend(fontsize=5.5, markerscale=4, ncol=2, loc='lower left', frameon=False, handletextpad=0.1)
cls = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
for k in range(8):
    m = y == k
    axes[1].scatter(e[m, 0], e[m, 1], s=1.5, color=TAB[k], lw=0, label=cls[k])
axes[1].set_title('(b) Fed-ISIC2019 by class', fontsize=7)
axes[1].legend(fontsize=5, markerscale=4, ncol=2, loc='lower left', frameon=False, handletextpad=0.1)
e, cen, y = embed('../02_Code/features/camelyon_biomedclip.npz', 4000)
for i, c in enumerate(sorted(np.unique(cen))):
    m = cen == c
    axes[2].scatter(e[m, 0], e[m, 1], s=1.5, color=TAB[i], lw=0, label=f'H{i + 1}')
axes[2].set_title('(c) Camelyon17 by hospital', fontsize=7)
axes[2].legend(fontsize=5.5, markerscale=4, ncol=2, loc='lower left', frameon=False, handletextpad=0.1)
for k, name in enumerate(['normal', 'tumour']):
    m = y == k
    axes[3].scatter(e[m, 0], e[m, 1], s=1.5, color=['#1f77b4', '#d62728'][k], lw=0, label=name)
axes[3].set_title('(d) Camelyon17 by class', fontsize=7)
axes[3].legend(fontsize=5.5, markerscale=4, loc='lower left', frameon=False, handletextpad=0.1)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout(pad=0.3)
fig.savefig(FIG / 'fig_tsne.pdf'); fig.savefig(FIG / 'fig_tsne.png', dpi=220)
plt.close(fig)

# prototype error bars
fig, axes = plt.subplots(1, 3, figsize=(7.2, 1.9))
meths = [('local', 'Local', '#7f7f7f'), ('global_dp', 'Global-DP', '#ff7f0e'), ('privfuse', 'PrivFuse', '#2ca02c')]
out = {}
for ax, (k, title) in zip(axes, [('fi', 'Fed-ISIC2019'), ('ca', 'Camelyon17'), ('tc', 'TCGA-CRC-DX')]):
    d = pd.read_csv(f'../04_Outputs/results/kbs/mcc/protoerr_{k}.csv')
    g = d.pivot_table(index=['rep', 'center', 'budget', 'cls'], columns='method', values='err').dropna()
    s = g.groupby(['rep', 'budget']).mean()
    for j, (m, lab, col) in enumerate(meths):
        mu = s[m].groupby('budget').mean(); sd = s[m].groupby('budget').std()
        ax.bar(np.arange(2) + (j - 1) * 0.26, mu.values, 0.26, yerr=sd.values, color=col, label=lab, capsize=2,
               error_kw=dict(lw=0.6))
        for b in (16, 64):
            out[(k, m, b)] = mu[b]
    ax.set_xticks([0, 1]); ax.set_xticklabels(['$n_b=16$', '$n_b=64$'], fontsize=6.5)
    ax.set_title(title, fontsize=7.5); ax.tick_params(labelsize=6.5); ax.grid(axis='y', alpha=.3)
    ax.set_ylim(0.1, None)
axes[0].set_ylabel('prototype error', fontsize=7)
axes[0].legend(fontsize=6, loc='upper right')
fig.tight_layout(pad=0.3)
fig.savefig(FIG / 'fig_proto_error.pdf'); fig.savefig(FIG / 'fig_proto_error.png', dpi=220)
with open('../04_Outputs/tables/numbers_protoerr.tex', 'w') as f:
    for (k, m, b), v in out.items():
        name = {'fi': 'FI', 'ca': 'CA', 'tc': 'TC'}[k] + {'local': 'Loc', 'global_dp': 'Glob', 'privfuse': 'PF'}[m] + \
            {16: 'Sixteen', 64: 'SixtyFour'}[b]
        f.write(f'\\newcommand{{\\kErr{name}}}{{{v:.3f}}}\n')
print('ok')
