"""Robustness summary for the KBS manuscript (eps=1, n_b in {16, 64}; re-runs in results/kbs/mcc/).
Per method, over the six dataset x budget settings:
  mean / worst gap in average BACC to the best method of each setting,
  negative-transfer frequency: share of (institution, run) pairs with BACC below Local LR,
  worst-institution loss: most negative institution-level mean difference to Local LR,
  rank: median and range over runs of the method's rank by average BACC.
TCGA-CRC-DX is evaluated in two ways: all 23 sites (pre-specified endpoint) and the sites whose test set
contains both classes (post hoc discrimination endpoint). Also: noise-calibration effect across budgets."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
OUT = Path('../04_Outputs/tables')
B = chr(92)
NAMES = {m: n for m, n, _ in T.METHODS}
NAMES.update({'eb_shrink': 'EB-Shrink', 'eb_shrink_oc': 'EB-Shrink+OC'})
ORDER = [m for m, *_ in T.METHODS][:-1] + ['eb_shrink', 'eb_shrink_oc', 'privfuse_oc']


def setting_stats(d):
    """d: one dataset x budget, columns center, rep, method, bacc."""
    site = d.groupby(['method', 'rep', 'center']).bacc.mean().unstack('method') * 100   # (rep, center) x method
    run_avg = site.groupby('rep').mean()                                                  # rep x method
    avg = run_avg.mean()
    gap = avg.max() - avg
    lr = site['local_lr']
    neg = (site.lt(lr, axis=0)).mean()
    inst = site.groupby('center').mean()
    worst_inst = inst.sub(inst['local_lr'], axis=0).min()
    ranks = run_avg.rank(axis=1, ascending=False)
    return gap, neg, worst_inst, ranks


def main():
    two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
    data = {}
    for k, fn in (('FI', 'eb_fi.csv'), ('CA', 'eb_ca.csv'), ('TC', 'eb_tc.csv')):
        e = pd.read_csv(Path('../04_Outputs/results/kbs/mcc') / fn); e['budget_label'] = e.budget_label.astype(str)
        e = e[e.eps == 1.0][T.KEY + ['method', 'bacc', 'mcc']]
        data[k] = pd.concat([T.load(k)[0], e])
    variants = {'pre': [('FI', None), ('CA', None), ('TC', None)], 'two': [('FI', None), ('CA', None), ('TC', two)]}
    res = {}
    for v, spec_ in variants.items():
        gaps, negs, wins, rks = [], [], [], []
        for key, sites in spec_:
            d = data[key] if sites is None else data[key][data[key].center.isin(sites)]
            for b in ('16', '64'):
                g, n, w, r = setting_stats(d[d.budget_label == b])
                gaps.append(g); negs.append(n); wins.append(w); rks.append(r)
        G, N, W = pd.concat(gaps, axis=1), pd.concat(negs, axis=1), pd.concat(wins, axis=1)
        R = pd.concat(rks)
        res[v] = pd.DataFrame({'mean_gap': G.mean(1), 'worst_gap': G.max(1), 'neg_freq': N.mean(1) * 100,
                               'worst_inst': W.min(1), 'rank_med': R.median(), 'rank_lo': R.min(), 'rank_hi': R.max(),
                               'rank_mean': R.mean()}).loc[ORDER]
        print(v); print(res[v].round(2).to_string())
    # LaTeX table (TCGA on two-class sites; pre-specified all-site version in parentheses for gaps)
    r, p = res['two'], res['pre']
    for v in res:
        res[v].rename(index=NAMES).to_csv(Path('../04_Outputs/results/kbs/mcc') / f'robust_{v}.csv')
    L = [B + 'begin{table}[t]', B + 'centering',
         B + 'caption{Robustness of the eleven methods over the six dataset $' + B + 'times$ local-size settings ($' + B
         + 'varepsilon=1$). Gap: difference in average BACC to the best method of each setting (mean and worst case, '
         'percentage points). Neg.: share of (institution, run) pairs in which the method is below Local LR. Worst inst.: '
         'most negative institution-level mean difference to Local LR. Rank: median (range) over runs of the rank by '
         'average BACC. Our estimators are shaded. TCGA-CRC-DX is evaluated on the institutions whose test set contains both classes; values with all '
         '23 institutions (pre-specified endpoint) are given in parentheses for the gaps.}' + B + 'label{tab:robust}',
         B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{2.5pt}',
         B + 'resizebox{' + B + 'columnwidth}{!}{%', B + 'begin{tabular}{lccccc}', B + 'toprule',
         'Methods & Mean gap & Worst gap & Neg. (' + B + '%) & Worst inst. & Rank' + B + B, B + 'midrule']
    for m in ORDER:
        if m == 'local_lr':
            neg, wi = '--', '--'
        else:
            neg, wi = f"{r.loc[m, 'neg_freq']:.0f}", f"${r.loc[m, 'worst_inst']:.1f}$"
        L.append((B + "rowcolor{oursbg}" if m in ("eb_shrink", "eb_shrink_oc", "privfuse_oc") else "") + f"{NAMES[m]}" + (" (ours)" if m in ("eb_shrink", "eb_shrink_oc", "privfuse_oc") else "") + f" & {r.loc[m, 'mean_gap']:.2f} ({p.loc[m, 'mean_gap']:.2f}) & {r.loc[m, 'worst_gap']:.2f} "
                 f"({p.loc[m, 'worst_gap']:.2f}) & {neg} & {wi} & {r.loc[m, 'rank_med']:.0f} "
                 f"({r.loc[m, 'rank_lo']:.0f}--{r.loc[m, 'rank_hi']:.0f})" + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}}', B + 'end{table}']
    (OUT / 'tab_robust.tex').write_text('\n'.join(L), encoding='utf-8')
    mac = []
    put = lambda k, v, f: mac.append(f'{B}newcommand{{{B}k{k}}}{{{f.format(v)}}}')
    tags = {'local_lr': 'LR', 'local_lda': 'LDA', 'dppl_cosine': 'DPPL', 'count_fusion': 'Proto', 'dp_global_lda': 'Glob',
            'scalar_eb': 'Shrink', 'peer_sim': 'Peer', 'dpfedavg_ft': 'DPFL', 'privfuse_oc': 'PF', 'eb_shrink': 'EB',
            'eb_shrink_oc': 'EBOC'}
    for m, t in tags.items():
        put(f'RPreMeanGap{t}', p.loc[m, 'mean_gap'], '{:.2f}')
        put(f'RPreWorstGap{t}', p.loc[m, 'worst_gap'], '{:.2f}')
        put(f'RMeanGap{t}', r.loc[m, 'mean_gap'], '{:.2f}')
        put(f'RWorstGap{t}', r.loc[m, 'worst_gap'], '{:.2f}')
        put(f'RNeg{t}', r.loc[m, 'neg_freq'], '{:.0f}')
        put(f'RWorstInst{t}', r.loc[m, 'worst_inst'], '{:.1f}')
        put(f'RRankMed{t}', r.loc[m, 'rank_med'], '{:.0f}')
    put('RRankPF', int(r['mean_gap'].rank().loc['privfuse_oc']), '{:d}')

    # noise calibration (NC) effect across budgets, from the full stored grids
    src = {'FI': '../04_Outputs/results/v6/final/biomedclip_d64.csv', 'CA': '../04_Outputs/results/v6/camelyon/record.csv'}
    rows = []
    for k, path in src.items():
        d = pd.read_csv(path); d['budget_label'] = d.budget_label.astype(str)
        d = d[d.method.isin(['privfuse_oc', 'privfuse_oc_nodp']) & np.isfinite(d.eps)]
        g = d.groupby(['eps', 'budget_label', 'method', 'rep', 'center']).bacc.mean() \
            .groupby(['eps', 'budget_label', 'method', 'rep']).mean().unstack('method')
        diff = (g['privfuse_oc'] - g['privfuse_oc_nodp']) * 100
        s = diff.groupby(['eps', 'budget_label']).agg(['mean', 'std', 'count'])
        s['se'] = s['std'] / np.sqrt(s['count'])
        s['dataset'] = k
        rows.append(s.reset_index())
    nc = pd.concat(rows)
    nc.to_csv('../04_Outputs/results/kbs/mcc/nc_effect.csv', index=False)
    for k in ('FI', 'CA'):
        s = nc[nc.dataset == k]
        put(f'NCmax{k}', s['mean'].max(), '{:.2f}')
        put(f'NCmin{k}', s['mean'].min(), '{:.2f}')
        put(f'NCpos{k}', int((s['mean'] - 2 * s['se'] > 0).sum()), '{:d}')
        put(f'NCneg{k}', int((s['mean'] + 2 * s['se'] < 0).sum()), '{:d}')
        put(f'NCcells{k}', len(s), '{:d}')
    (OUT / 'numbers_robust.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
    print(nc.groupby('dataset')['mean'].describe().round(2))
    for k in ('FI', 'CA'):
        s = nc[nc.dataset == k]
        print(k, 'cells sig+', int((s['mean'] - 2 * s['se'] > 0).sum()), 'sig-', int((s['mean'] + 2 * s['se'] < 0).sum()), 'of', len(s))


if __name__ == '__main__':
    main()
