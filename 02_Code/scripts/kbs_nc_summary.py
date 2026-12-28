"""Summarize kbs_nc_budget.py: effect of privacy-noise calibration (NC) and of the usability check by privacy budget.
Differences are paired within (run, institution); means over institutions per run, then mean and 2 SE over runs.
TCGA-CRC-DX: institutions with both test classes. Writes figures/fig_nc_budget.pdf and generated/numbers_nc.tex."""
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
M = Path('../04_Outputs/results/kbs/mcc')
FIG = Path('../04_Outputs/figures')
OUT = Path('../04_Outputs/tables')
B = chr(92)
two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
DS = [('FI', 'nc_fi.csv', 'Fed-ISIC2019'), ('CA', 'nc_ca.csv', 'Camelyon17'), ('TC', 'nc_tc.csv', 'TCGA-CRC-DX (two-class sites)')]


def paired(d, a, b, col):
    w = d.pivot_table(index=['budget', 'eps', 'rep', 'center'], columns='arm', values=col)
    diff = (w[a] - w[b]).groupby(['budget', 'eps', 'rep']).mean()
    g = diff.groupby(['budget', 'eps'])
    return pd.DataFrame({'mean': g.mean(), 'se': g.std() / np.sqrt(g.count())})


mac, summ = [], {}
put = lambda k, v, f: mac.append(f'{B}newcommand{{{B}k{k}}}{{{f.format(v)}}}')
fig, axes = plt.subplots(2, 3, figsize=(7.2, 3.6))
for j, (key, fn, title) in enumerate(DS):
    d = pd.read_csv(M / fn)
    if key == 'TC':
        d = d[d.center.isin(two)]
    d['bacc'] *= 100; d['neg'] *= 100
    rb = paired(d, 'full', 'no_nc', 'bacc')
    rn = paired(d, 'full', 'no_nc', 'neg')
    re_ = paired(d, 'full', 'no_nc', 'proto_sqerr')
    base_err = d[d.arm == 'no_nc'].groupby(['budget', 'eps']).proto_sqerr.mean()
    rg = paired(d, 'no_nc', 'agnostic', 'bacc')
    use = d[d.arm == 'full'].groupby(['budget', 'eps']).usable_share.mean() * 100
    for b, c in ((16, '#d62728'), (64, '#1f77b4')):
        x = np.array(sorted(d.eps.unique()))
        m, s = rb.loc[b]['mean'].reindex(x), rb.loc[b]['se'].reindex(x)
        axes[0, j].errorbar(x, m, yerr=2 * s, marker='o', ms=3, capsize=2, lw=1, color=c, label=f'$n_b$={b}')
        m, s = rn.loc[b]['mean'].reindex(x), rn.loc[b]['se'].reindex(x)
        axes[1, j].errorbar(x, m, yerr=2 * s, marker='o', ms=3, capsize=2, lw=1, color=c)
        bt = {16: 'Sixteen', 64: 'SixtyFour'}[b]
        for e, et in ((0.25, 'Quarter'), (1.0, 'One'), (8.0, 'Eight')):
            put(f'NCb{key}{bt}{et}', rb.loc[(b, e), 'mean'], '{:.2f}')
            put(f'NCn{key}{bt}{et}', rn.loc[(b, e), 'mean'], '{:.1f}')
            put(f'NCe{key}{bt}{et}', 100 * re_.loc[(b, e), 'mean'] / base_err.loc[(b, e)], '{:.1f}')
            put(f'Use{key}{bt}{et}', use.loc[(b, e)], '{:.0f}')
            put(f'Gate{key}{bt}{et}', rg.loc[(b, e), 'mean'], '{:.2f}')
        summ[(key, b)] = dict(bacc_pos=int(((rb.loc[b]['mean'] - 2 * rb.loc[b]['se']) > 0).sum()),
                              bacc_neg=int(((rb.loc[b]['mean'] + 2 * rb.loc[b]['se']) < 0).sum()),
                              err_lower=int((re_.loc[b]['mean'] < 0).sum()), cells=len(rb.loc[b]),
                              gate_max=float(rg.loc[b]['mean'].abs().max()), use_min=float(use.loc[b].min()))
    for i in range(2):
        ax = axes[i, j]
        ax.axhline(0, color='k', lw=0.6); ax.set_xscale('log', base=2)
        ax.set_xticks([0.25, 0.5, 1, 2, 4, 8]); ax.set_xticklabels(['0.25', '0.5', '1', '2', '4', '8'], fontsize=6.5)
        ax.tick_params(labelsize=6.5); ax.grid(alpha=.3)
    axes[0, j].set_title(title, fontsize=7.5)
    axes[1, j].set_xlabel(r'privacy budget $\varepsilon$', fontsize=7)
axes[0, 0].set_ylabel(r'$\Delta$BACC (pp)', fontsize=7)
axes[1, 0].set_ylabel(r'$\Delta$neg. transfer (pp)', fontsize=7)
axes[0, 0].legend(fontsize=6)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / 'fig_nc_budget.pdf'); fig.savefig(FIG / 'fig_nc_budget.png', dpi=200)
for (key, b), v in summ.items():
    bt = {16: 'Sixteen', 64: 'SixtyFour'}[b]
    put(f'NCpos{key}{bt}', v['bacc_pos'], '{:d}'); put(f'NCneg{key}{bt}', v['bacc_neg'], '{:d}')
    put(f'NCerr{key}{bt}', v['err_lower'], '{:d}'); put(f'GateMax{key}{bt}', v['gate_max'], '{:.2f}')
    put(f'UseMin{key}{bt}', v['use_min'], '{:.0f}')
    print(key, b, v)
(OUT / 'numbers_nc.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac))
