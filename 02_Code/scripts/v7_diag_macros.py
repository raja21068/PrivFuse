"""Macros for the exploratory TCGA component diagnostic (v6 runner, 5 reps, eps=1)."""
from pathlib import Path

import pandas as pd

BS = chr(92)
d = pd.read_csv('../04_Outputs/results/v7/cluster/tcga_v6diag.csv')
d['budget_label'] = d.budget_label.astype(str)
t = d.groupby(['budget_label', 'center', 'method']).bacc.mean().groupby(['budget_label', 'method']).mean().unstack()
M = []
for b, bt in (('64', 'SixtyFour'), ('all', 'All')):
    for m, lab in (('dp_global_lda', 'Glob'), ('global_oc_lda', 'GlobOC'), ('peer_only_lda', 'Peer'),
                   ('local_lda', 'LocLDA'), ('local_lr', 'LocLR'), ('privfuse_oc', 'PF'), ('shrink_spec', 'Spec')):
        M.append(f'{BS}newcommand{{{BS}numDiag{lab}{bt}}}{{{t.loc[b, m]:.3f}}}')
Path('../04_Outputs/results/v7/analysis/numbers_diag.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
print('\n'.join(M))
