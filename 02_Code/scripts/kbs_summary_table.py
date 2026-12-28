"""Compact main-text comparison table (11 methods x 3 datasets x 2 local sizes; BACC and MCC averaged over institutions).
TCGA-CRC-DX on the institutions whose test set contains both classes. Same sources as the per-client tables."""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
B = chr(92)
M = Path('../04_Outputs/results/kbs/mcc')
ROWS = [('local_lr', 'Local LR', ''), ('local_lda', 'Local LDA', ''), ('dppl_cosine', 'DPPL', '(AAAI2025)'),
        ('count_fusion', 'FedProto-DP', '(AAAI2022)'), ('dp_global_lda', 'Global-DP', ''),
        ('dpfedavg_ft', 'DP-FedAvg+FT', '(ICLR2018)'),
        ('scalar_eb', 'Scalar-Shrink', '(FL-ICML2021)'), ('peer_sim', 'Peer-Weight', '(ICLR2021)'), ('eb_shrink', 'EB-Shrink', ''), ('eb_shrink_oc', 'EB-Shrink+OC', ''),
        ('privfuse_oc', 'PrivFuse', '')]
two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
res = {}
for key, eb in (('FI', 'eb_fi.csv'), ('CA', 'eb_ca.csv'), ('TC', 'eb_tc.csv')):
    d, _ = T.load(key)
    e = pd.read_csv(M / eb); e['budget_label'] = e.budget_label.astype(str)
    d = pd.concat([d, e[e.eps == 1.0][T.KEY + ['method', 'bacc', 'mcc']]])
    if key == 'TC':
        d = d[d.center.isin(two)]
    for b in ('16', '64'):
        mb, sb = T.site_stats(d, b, 'bacc'); mm, _ = T.site_stats(d, b, 'mcc')
        res[(key, b)] = (mb['AVG'] * 100, sb['AVG'] * 100, mm['AVG'])
cols = [(k, b) for k in ('FI', 'CA', 'TC') for b in ('16', '64')]
L = [B + 'begin{table*}[t]', B + 'centering',
     B + 'caption{Classification performance of eleven methods ($' + B + 'varepsilon=1$, $' + B + 'delta=10^{-5}$): BACC in '
     + B + '% with its standard deviation over 20 runs, and MCC in brackets, averaged over institutions. TCGA-CRC-DX: the '
     + str(len(two)) + ' institutions whose test set contains both classes. The best BACC in each column is in bold; the best among the personalized fusion methods (last block) is underlined; our estimators are shaded. Worst rank: lowest rank of the method among the eleven over all runs and settings (best in bold). '
     'Per-client results and the pre-specified all-site TCGA-CRC-DX endpoint are given in the Supplementary Material.}'
     + B + 'label{tab:summary}', B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{3pt}',
     B + 'resizebox{' + B + 'textwidth}{!}{%', B + 'begin{tabular}{l' + 'c' * 7 + '}', B + 'toprule',
     ' & ' + B + 'multicolumn{2}{c}{Fed-ISIC2019 (6 sites)} & ' + B + 'multicolumn{2}{c}{Camelyon17 (5 sites)} & '
     + B + 'multicolumn{2}{c}{TCGA-CRC-DX (' + str(len(two)) + ' sites)} & Worst' + B + B,
     B + 'cmidrule(lr){2-3}' + B + 'cmidrule(lr){4-5}' + B + 'cmidrule(lr){6-7}',
     'Methods & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$ & rank' + B + B, B + 'midrule']
best = {c: max(res[c][0].loc[m] for m, *_ in ROWS) for c in cols}
PERS = ('scalar_eb', 'peer_sim', 'eb_shrink', 'eb_shrink_oc', 'privfuse_oc')
bestp = {c: max(res[c][0].loc[m] for m in PERS) for c in cols}
# worst rank over runs and settings, from kbs_robustness.py (same data, TCGA on two-class sites)
rk = pd.read_csv('../04_Outputs/results/kbs/mcc/robust_two.csv', index_col=0)['rank_hi']
DISP = {'local_lr': 'Local LR', 'local_lda': 'Local LDA', 'dppl_cosine': 'DPPL', 'count_fusion': 'FedProto-DP',
        'dp_global_lda': 'Global-DP', 'scalar_eb': 'Scalar-Shrink', 'peer_sim': 'Peer-Weight', 'dpfedavg_ft': 'DP-FedAvg+FT',
        'eb_shrink': 'EB-Shrink', 'eb_shrink_oc': 'EB-Shrink+OC', 'privfuse_oc': 'PrivFuse'}
wr = {m: int(rk[DISP[m]]) for m, *_ in ROWS}
bestwr = min(wr.values())
for m, name, venue in ROWS:
    cells = []
    for c in cols:
        v, sd, mc = res[c][0].loc[m], res[c][1].loc[m], res[c][2].loc[m]
        num = f'{v:.2f}'
        if m in PERS and abs(v - bestp[c]) < 1e-9:
            num = B + 'underline{' + num + '}'
        if abs(v - best[c]) < 1e-9:
            num = B + 'textbf{' + num + '}'
        cells.append(num + f' ({sd:.2f}) [{mc:.2f}]')
    cells.append(B + 'textbf{' + str(wr[m]) + '}' if wr[m] == bestwr else str(wr[m]))
    L.append((B + 'rowcolor{oursbg}' if m in ('eb_shrink', 'eb_shrink_oc', 'privfuse_oc') else '') + f'{name} {venue}'.strip() + (' (ours)' if m in ('eb_shrink', 'eb_shrink_oc', 'privfuse_oc') else '') + ' & ' + ' & '.join(cells) + B + B)
    if m in ('local_lda', 'dp_global_lda', 'dpfedavg_ft'):
        L.append(B + 'midrule')
L += [B + 'bottomrule', B + 'end{tabular}}', B + 'end{table*}']
Path('../04_Outputs/tables/tab_summary.tex').write_text('\n'.join(L), encoding='utf-8')
print('\n'.join(L[-16:-3]))
