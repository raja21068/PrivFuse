"""External replication on Camelyon17-WILDS: tables and LaTeX macros (numbers_cam.tex)."""
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

ORDER = ['16', '32', '64', '128', '256', 'all']
LAB = {'local_lr': 'Local LR', 'local_lda': 'Local LDA', 'dppl_cosine': 'DPPL-style cosine',
       'dp_global_lda': 'Global DP prototypes (LDA)', 'count_fusion': 'Count-weighted fusion',
       'privfuse_oc': 'PrivFuse', 'ens_privfuse_lr': 'Ensemble LR + PrivFuse', 'ens_local_lr_lda': 'Ensemble LR + local LDA'}
ROOT = Path('../04_Outputs/results/v6/camelyon')
OUT = Path('../04_Outputs/results/v6/analysis')


def signflip(v):
    v = np.asarray(v)
    s = [abs(np.mean(v * np.array(x))) for x in itertools.product((-1, 1), repeat=len(v))]
    return float(np.mean(np.array(s) >= abs(v.mean()) - 1e-12))


def main():
    M, S = [], {}
    put = lambda k, v, f='{:+.3f}': M.append(f'\\newcommand{{\\num{k}}}{{{f.format(v)}}}')
    for unit, fn in (('Rec', 'record.csv'), ('Pat', 'patient.csv')):
        d = pd.read_csv(ROOT / fn)
        d['budget_label'] = d.budget_label.astype(str)
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        prim = cm.loc[(1.0, '64')]
        meths = [m for m in LAB if m in prim.columns]
        tab = prim[meths].T
        tab.columns = [f'H{c}' for c in tab.columns]
        tab['Mean'] = tab.mean(1)
        tab.index = [LAB[m] for m in tab.index]
        tab.round(4).to_csv(OUT / f'table_camelyon_{unit}.csv')
        S[unit] = {}
        for comp, tag in (('local_lda', 'LDA'), ('local_lr', 'LR'), ('dp_global_lda', 'GDP'), ('count_fusion', 'CF'),
                          ('dppl_cosine', 'DPPL')):
            diff = prim['privfuse_oc'] - prim[comp]
            S[unit][tag] = dict(mean=float(diff.mean()), npos=int((diff > 0).sum()), p=signflip(diff.values),
                                per_center=diff.round(4).to_dict())
            put(f'Cam{unit}{tag}', float(diff.mean()))
            put(f'Cam{unit}{tag}N', int((diff > 0).sum()), '{:d}')
            put(f'Cam{unit}{tag}P', signflip(diff.values), '{:.3f}')
        for m, lab in (('privfuse_oc', 'PF'), ('local_lr', 'LR'), ('local_lda', 'LDA'), ('dp_global_lda', 'GDP')):
            put(f'Cam{unit}Mean{lab}', float(prim[m].mean()), '{:.3f}')
        for comp, tag in (('local_lda', 'LDA'), ('local_lr', 'LR')):
            g = (cm['privfuse_oc'] - cm[comp]).groupby(['eps', 'budget_label']).mean().unstack()[ORDER]
            n = ((cm['privfuse_oc'] - cm[comp]) > 0).groupby(['eps', 'budget_label']).sum().unstack()[ORDER]
            g.round(4).to_csv(OUT / f'camelyon_{unit}_gain_vs_{comp}.csv')
            n.to_csv(OUT / f'camelyon_{unit}_npos_vs_{comp}.csv')
            for e, et in ((1.0, 'One'), (4.0, 'Four'), (float('inf'), 'Inf')):
                for b, bt in (('16', 'Sixteen'), ('64', 'SixtyFour'), ('256', 'TwoFiveSix'), ('all', 'All')):
                    put(f'Cam{unit}G{tag}{et}{bt}', float(g.loc[e, b]))
                    put(f'Cam{unit}G{tag}{et}{bt}N', int(n.loc[e, b]), '{:d}')
        if unit == 'Rec':
            # grid table vs local LR and local LDA
            gl = pd.read_csv(OUT / 'camelyon_Rec_gain_vs_local_lda.csv', index_col=0)
            gr = pd.read_csv(OUT / 'camelyon_Rec_gain_vs_local_lr.csv', index_col=0)
            nl = pd.read_csv(OUT / 'camelyon_Rec_npos_vs_local_lda.csv', index_col=0)
            nr = pd.read_csv(OUT / 'camelyon_Rec_npos_vs_local_lr.csv', index_col=0)
            lab = lambda e: '$\\infty$' if not np.isfinite(float(e)) else f'{float(e):g}'
            L = ['\\begin{table}[t]', '\\centering\\scriptsize',
                 '\\caption{External replication on Camelyon17-WILDS (five hospitals, patient-disjoint test split, '
                 'record-level DP, frozen v6 design). Gain of PrivFuse in hospital-mean balanced accuracy over local LDA '
                 '(top) and local LR (bottom), with the number of hospitals (of five) showing a gain; 20 repetitions.}'
                 '\\label{tab:camelyon}', '\\begin{tabular}{l' + 'c' * 6 + '}', '\\toprule',
                 '$\\varepsilon$ & ' + ' & '.join(f'$n_b$={b}' for b in ORDER) + '\\\\', '\\midrule',
                 '\\multicolumn{7}{l}{\\emph{vs.\\ local LDA}}\\\\']
            for e in gl.index:
                L.append(lab(e) + ' & ' + ' & '.join(f'{gl.loc[e, b]:+.3f} ({int(nl.loc[e, b])})' for b in ORDER) + '\\\\')
            L.append('\\midrule\\multicolumn{7}{l}{\\emph{vs.\\ local LR}}\\\\')
            for e in gr.index:
                L.append(lab(e) + ' & ' + ' & '.join(f'{gr.loc[e, b]:+.3f} ({int(nr.loc[e, b])})' for b in ORDER) + '\\\\')
            L += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
            (OUT / 'table_camelyon_grid.tex').write_text('\n'.join(L), encoding='utf-8')
            t = tab
            Lp = ['\\begin{table}[t]', '\\centering\\scriptsize',
                  '\\caption{Camelyon17-WILDS, primary setting ($\\varepsilon=1$, $n_b=64$, record-level), balanced accuracy '
                  'per hospital (H0--H4), mean over 20 repetitions.}\\label{tab:camelyon_primary}',
                  '\\begin{tabular}{l' + 'r' * len(t.columns) + '}', '\\toprule',
                  ' & '.join([''] + list(t.columns)) + '\\\\', '\\midrule']
            for i, row in t.iterrows():
                Lp.append(i + ' & ' + ' & '.join(f'{v:.3f}' for v in row) + '\\\\')
            Lp += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
            (OUT / 'table_camelyon_primary.tex').write_text('\n'.join(Lp), encoding='utf-8')
    (OUT / 'numbers_cam.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'camelyon_summary.json').write_text(json.dumps(S, indent=1))
    print(json.dumps(S, indent=1))


if __name__ == '__main__':
    main()
