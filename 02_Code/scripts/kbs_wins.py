"""Head-to-head counts for the manuscript: PrivFuse vs Local LR and vs selected baselines over the full stored grid
(3 datasets x 7 privacy budgets incl. no noise x 6 local sizes; institution-averaged BACC; ties: |diff| <= 0.05 points),
and wins over each method in the six main settings (eps=1). TCGA-CRC-DX: institutions with both test classes.
Sources: results/v7/test/*.csv (pf_lw_prop == PrivFuse, checked in kbs_fig_regime.py) and results/kbs/mcc/. Run from code/."""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
R = Path('../04_Outputs/results')
OUT = Path('../04_Outputs/tables')
B = chr(92)
two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
mac = []
put = lambda k, v: mac.append(f'{B}newcommand{{{B}kW{k}}}{{{v}}}')

tot = {}
for key, fn in (('FI', 'fedisic_biomedclip.csv'), ('CA', 'camelyon.csv'), ('TC', 'tcga.csv')):
    d = pd.read_csv(R / 'v7/test' / fn); d['budget_label'] = d.budget_label.astype(str)
    if key == 'TC':
        d = d[d.center.isin(two)]
    g = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack().groupby(['eps', 'budget_label']).mean()
    put(f'{key}Cells', len(g))
    for comp, t in (('local_lr', 'LR'), ('dp_global_lda', 'Glob'), ('peer_sim', 'Peer'), ('scalar_eb', 'Shrink')):
        diff = (g['pf_lw_prop'] - g[comp]) * 100
        w, l = int((diff > 0.05).sum()), int((diff < -0.05).sum())
        put(f'{key}{t}Win', w); put(f'{key}{t}Loss', l)
        put(f'{key}{t}Mean', f'{diff.mean():.1f}'); put(f'{key}{t}Worst', f'{diff.min():.1f}')
        a = tot.setdefault(t, [0, 0, 0]); a[0] += w; a[1] += len(diff) - w - l; a[2] += l
for t, (w, ti, l) in tot.items():
    put(f'{t}Win', w); put(f'{t}Tie', ti); put(f'{t}Loss', l); put(f'{t}Cells', w + ti + l)
    put(f'{t}WinPct', f'{100 * w / (w + ti + l):.0f}')

res = {}
for k, eb in (('FI', 'eb_fi.csv'), ('CA', 'eb_ca.csv'), ('TC', 'eb_tc.csv')):
    d, _ = T.load(k)
    e = pd.read_csv(R / 'kbs/mcc' / eb); e['budget_label'] = e.budget_label.astype(str)
    d = pd.concat([d, e[e.eps == 1.0][T.KEY + ['method', 'bacc', 'mcc']]])
    if k == 'TC':
        d = d[d.center.isin(two)]
    for b in ('16', '64'):
        res[(k, b)] = d[d.budget_label == b].groupby(['method', 'center']).bacc.mean().groupby('method').mean() * 100
D = pd.DataFrame(res)
wins = (D.loc['privfuse_oc'] > D).sum(1).drop('privfuse_oc')
rank = D.rank(ascending=False).loc['privfuse_oc']
put('RankBest', int(rank.min())); put('RankWorst', int(rank.max()))
put('MainOthers', len(wins)); put('MainBeatAtLeastHalf', int((wins >= 3).sum()))
for m, t in (('local_lr', 'LR'), ('local_lda', 'LDA'), ('scalar_eb', 'Shrink'), ('peer_sim', 'Peer'), ('dpfedavg_ft', 'DPFL'),
             ('dppl_cosine', 'DPPL'), ('dp_global_lda', 'Glob'), ('count_fusion', 'Proto'), ('eb_shrink', 'EB'),
             ('eb_shrink_oc', 'EBOC')):
    put(f'Main{t}', int(wins[m]))
(OUT / 'numbers_wins.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
print('\n'.join(mac))
