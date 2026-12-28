"""Supplementary tables of the revision, from results/r1/loo_paired.csv (no new evaluation)."""
import pandas as pd
from pathlib import Path
R = Path(__file__).resolve().parents[2]; d = pd.read_csv(R / '04_Outputs/results/r1/loo_paired.csv')
nz = lambda v: f'{round(v, 1) + 0.0:.1f}'
out = [r'\begin{table}[t]', r'\centering\scriptsize',
       r'\caption{EB-Shrink+OC minus one-shot global models: mean paired difference in BACC (points) with its 95\% bootstrap interval over institutions. Peers: the global model uses peer packets only. All: it also uses the packet of the target, computed from its full training set. Development: 21 institutions; TCGA-STAD: five institutions.}\label{tab:r1loo}',
       r'\setlength{\tabcolsep}{3pt}', r'\resizebox{\textwidth}{!}{%', r'\begin{tabular}{lllccccc}', r'\toprule',
       r'Global model & Packets & $n_b$ & Development & Fed-ISIC2019 & Camelyon17 & TCGA-CRC-DX & TCGA-STAD\\']
for conf, eps in (('main_eps1', 1), ('main_eps4', 4)):
    out += [r'\midrule', rf'\multicolumn{{8}}{{l}}{{\emph{{$\varepsilon={eps}$}}}}\\']
    for m, n in (('dppl', 'DPPL'), ('glda', 'Global-DP'), ('dpgh', 'DP Gaussian head')):
        for s, sn in (('loo', 'Peers'), ('all', 'All')):
            for b in (16, 64):
                c = []
                for ds in ('dev', 'fi', 'ca', 'tc', 'st'):
                    q = d[(d.conf == conf) & (d.ds == ds) & (d.n_b == b) & (d.a == 'eb_shrink_oc') & (d.b == f'{m}_{s}')]
                    assert len(q) == 1, (conf, ds, b, m, s, len(q)); q = q.iloc[0]
                    c.append(f"${nz(q['mean'])}$ [${nz(q.lo)}$, ${nz(q.hi)}$]")
                out.append(f'{n} & {sn} & {b} & ' + ' & '.join(c) + r'\\')
out += [r'\bottomrule', r'\end{tabular}}', r'\end{table}']
(R / '04_Outputs/tables/tab_r1loo.tex').write_text('\n'.join(out) + '\n', encoding='utf8'); print('ok', len(out))
