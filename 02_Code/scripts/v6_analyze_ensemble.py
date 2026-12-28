"""Deviation 3 (post hoc, exploratory): probability-averaging ensembles."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['16', '32', '64', '128', '256', 'all']


def main(root='../04_Outputs/results/v6/final_dev3', final='../04_Outputs/results/v6/final', out='../04_Outputs/results/v6/analysis'):
    out = Path(out)
    res, macros = {}, []
    for enc, fn, ref in (('B', 'biomedclip_d64_ens.csv', 'biomedclip_d64.csv'),
                         ('L', 'clipl14_d64_ens.csv', 'clipl14_d64.csv')):
        d = pd.read_csv(Path(root) / fn)
        d['budget_label'] = d['budget_label'].astype(str)
        # reproducibility check against the earlier final run
        r = pd.read_csv(Path(final) / ref)
        r['budget_label'] = r['budget_label'].astype(str)
        k = ['center', 'rep', 'eps', 'budget_label', 'method']
        m = d.merge(r, on=k, suffixes=('', '_ref'))
        res[f'{enc}_max_abs_diff_shared_methods'] = float((m.bacc - m.bacc_ref).abs().max())
        res[f'{enc}_n_shared_rows'] = int(len(m))
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        for comp in ('ens_local_lr_lda', 'local_lr'):
            diff = cm['ens_privfuse_lr'] - cm[comp]
            g = diff.groupby(['eps', 'budget_label']).mean().unstack()[ORDER]
            npos = (diff > 0).groupby(['eps', 'budget_label']).sum().unstack()[ORDER]
            g.round(4).to_csv(out / f'dev3_{enc}_gain_ens_vs_{comp}.csv')
            npos.to_csv(out / f'dev3_{enc}_npos_ens_vs_{comp}.csv')
            tag = 'Ctrl' if comp == 'ens_local_lr_lda' else 'LR'
            for e, et in ((1.0, 'One'), (4.0, 'Four')):
                for b, bt in (('16', 'Sixteen'), ('64', 'SixtyFour'), ('256', 'TwoFiveSix'), ('all', 'All')):
                    macros.append(f'\\newcommand{{\\numEns{enc}{tag}{et}{bt}}}{{{g.loc[e, b]:+.3f}}}')
                    macros.append(f'\\newcommand{{\\numEns{enc}{tag}{et}{bt}N}}{{{int(npos.loc[e, b])}}}')
        prim = cm.loc[(1.0, '64')]
        res[f'{enc}_primary_means'] = prim[['local_lr', 'local_lda', 'privfuse_oc', 'ens_local_lr_lda',
                                            'ens_privfuse_lr']].mean().round(4).to_dict()
        for col, lab in (('ens_privfuse_lr', 'EnsPF'), ('ens_local_lr_lda', 'EnsLoc'), ('local_lr', 'LocLR')):
            macros.append(f'\\newcommand{{\\numMean{enc}{lab}}}{{{prim[col].mean():.3f}}}')
        # table for manuscript: BiomedCLIP grid vs control
    gB = pd.read_csv(out / 'dev3_B_gain_ens_vs_ens_local_lr_lda.csv', index_col=0)
    nB = pd.read_csv(out / 'dev3_B_npos_ens_vs_ens_local_lr_lda.csv', index_col=0)
    gL = pd.read_csv(out / 'dev3_B_gain_ens_vs_local_lr.csv', index_col=0)
    nL = pd.read_csv(out / 'dev3_B_npos_ens_vs_local_lr.csv', index_col=0)
    lines = ['\\begin{table}[t]', '\\centering\\scriptsize',
             '\\caption{Exploratory post hoc extension (Deviation~3). Gain in center-mean balanced accuracy of the '
             'ensemble ``local LR + PrivFuse-LDA'' over (top) the matched no-sharing ensemble ``local LR + local LDA'' '
             'and (bottom) local LR, with the number of centers (of six) showing a gain. BiomedCLIP, $d=64$, 20 '
             'repetitions, official test.}\\label{tab:ens}',
             '\\begin{tabular}{l' + 'c' * 6 + '}', '\\toprule',
             '$\\varepsilon$ & ' + ' & '.join(f'$n_b$={b}' for b in ORDER) + '\\\\', '\\midrule',
             '\\multicolumn{7}{l}{\\emph{vs.\\ local LR + local LDA ensemble}}\\\\']
    lab = lambda e: '$\\infty$' if not np.isfinite(float(e)) else f'{float(e):g}'
    for e in gB.index:
        lines.append(lab(e) + ' & ' + ' & '.join(f'{gB.loc[e, b]:+.3f} ({int(nB.loc[e, b])})' for b in ORDER) + '\\\\')
    lines.append('\\midrule\\multicolumn{7}{l}{\\emph{vs.\\ local LR}}\\\\')
    for e in gL.index:
        lines.append(lab(e) + ' & ' + ' & '.join(f'{gL.loc[e, b]:+.3f} ({int(nL.loc[e, b])})' for b in ORDER) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    (out / 'table_dev3_ensemble.tex').write_text('\n'.join(lines), encoding='utf-8')
    (out / 'numbers_ens.tex').write_text('\n'.join(macros) + '\n', encoding='utf-8')
    (out / 'dev3_summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))
    print(gB.to_string()); print(gL.to_string())


if __name__ == '__main__':
    main()
