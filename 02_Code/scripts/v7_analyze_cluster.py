"""Analyse the exploratory cluster-aware PrivFuse runs (Deviation 5); writes numbers_cluster.tex + table."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

C = Path('../04_Outputs/results/v7/cluster')
REF = Path('../04_Outputs/results/v7/test')
OUT = Path('../04_Outputs/results/v7/analysis')
BS = chr(92)


def main():
    M, S = [], {}
    rows_tab = []
    for key, fn, ref, name in (('CA', 'camelyon_test.csv', 'camelyon.csv', 'Camelyon17-WILDS'),
                               ('TC', 'tcga_test.csv', 'tcga.csv', 'TCGA-CRC-DX')):
        d = pd.read_csv(C / fn); d['budget_label'] = d.budget_label.astype(str)
        r = pd.read_csv(REF / ref); r['budget_label'] = r.budget_label.astype(str)
        k = ['center', 'rep', 'eps', 'budget_label', 'method']
        m = d.merge(r, on=k, suffixes=('', '_ref'))
        S[f'{key}_repro_max_abs_diff'] = float((m.bacc - m.bacc_ref).abs().max())
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        for b, bt in (('64', 'SixtyFour'), ('all', 'All'), ('16', 'Sixteen')):
            p = cm.loc[(1.0, b)]
            for a_, b_, tag in (('pf_lw_prop_cluster', 'pf_lw_prop', 'ClvsSix'), ('pf_lw_prop_cluster', 'local_lr', 'ClvsLR'),
                                ('privfuse_v7_cluster', 'privfuse_v7', 'ClSevenvsSeven')):
                diff = p[a_] - p[b_]
                M.append(f'{BS}newcommand{{{BS}numCl{key}{tag}{bt}}}{{{diff.mean():+.3f}}}')
                M.append(f'{BS}newcommand{{{BS}numCl{key}{tag}{bt}N}}{{{int((diff > 0).sum())}}}')
            for meth, lab in (('pf_lw_prop_cluster', 'Cl'), ('pf_lw_prop', 'Six'), ('local_lr', 'LR')):
                M.append(f'{BS}newcommand{{{BS}numCl{key}Mean{lab}{bt}}}{{{p[meth].mean():.3f}}}')
            rows_tab.append(dict(dataset=name, n_b=b, local_lr=p['local_lr'].mean(), pf_v6=p['pf_lw_prop'].mean(),
                                 pf_v6_cluster=p['pf_lw_prop_cluster'].mean(), pf_v7=p['privfuse_v7'].mean(),
                                 pf_v7_cluster=p['privfuse_v7_cluster'].mean(), sites=int(p.shape[0])))
        deff = d[(d.method == 'local_lr') & (d.eps == 1.0)].groupby('budget_label').mean_deff.mean()
        S[f'{key}_mean_deff_by_budget'] = deff.round(2).to_dict()
        M.append(f'{BS}newcommand{{{BS}numCl{key}DeffAll}}{{{deff["all"]:.1f}}}')
        M.append(f'{BS}newcommand{{{BS}numCl{key}DeffSixtyFour}}{{{deff["64"]:.1f}}}')
    T = pd.DataFrame(rows_tab)
    T.round(4).to_csv(OUT / 'table_cluster.csv', index=False)
    L = [BS + 'begin{table}[t]', BS + 'centering' + BS + 'scriptsize',
         BS + 'caption{Exploratory (Deviation~5): cluster-aware PrivFuse, which uses an effective local count from the '
         "site's own patient-level variance, on the two patient-clustered benchmarks. Site-mean balanced accuracy at "
         '$' + BS + 'varepsilon=1$, 20 repetitions.}' + BS + 'label{tab:cluster}',
         BS + 'begin{tabular}{llrrrrr}', BS + 'toprule',
         'Dataset & $n_b$ & Local LR & PrivFuse v6 & v6 cluster-aware & PrivFuse v7 & v7 cluster-aware' + BS + BS,
         BS + 'midrule']
    for _, r_ in T.iterrows():
        L.append(f"{r_.dataset} & {r_.n_b} & {r_.local_lr:.3f} & {r_.pf_v6:.3f} & {r_.pf_v6_cluster:.3f} & "
                 f"{r_.pf_v7:.3f} & {r_.pf_v7_cluster:.3f}" + BS + BS)
    L += [BS + 'bottomrule', BS + 'end{tabular}', BS + 'end{table}']
    (OUT / 'table_cluster.tex').write_text('\n'.join(L), encoding='utf-8')
    (OUT / 'numbers_cluster.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'cluster_summary.json').write_text(json.dumps(S, indent=1))
    print(T.round(3).to_string()); print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
