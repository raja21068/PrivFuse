"""Component analysis (journal revision): weighting scheme x offset correction x noise calibration, eps=1.
All arms use the same frozen features, splits, DP packets, LDA classifier and Ledoit-Wolf covariance.
TCGA-CRC-DX on the institutions with both test classes. Writes generated/tab_ablation.tex and numbers_comp.tex."""
import importlib.util
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(spec)
spec.loader.exec_module(T)
M = Path('../04_Outputs/results/kbs/mcc')
OUT = Path('../04_Outputs/tables')
B = chr(92)
ARMS = [('local_lda', 'Local prototypes (no sharing)', '--', '--', '--'),
        ('shrink_dp', 'Gap-based scalar, per class', 'scalar', '', B + 'checkmark'),
        ('eb_shrink', 'Hierarchical scalar (EB)', 'scalar', '', B + 'checkmark'),
        ('shrink_spec', 'Direction-wise', 'direction', '', B + 'checkmark'),
        ('eb_shrink_oc', 'Hierarchical scalar (EB) + OC', 'scalar', B + 'checkmark', B + 'checkmark'),
        ('privfuse_oc_nodp', 'Direction-wise + OC, without NC', 'direction', B + 'checkmark', ''),
        ('privfuse_oc', 'PrivFuse: direction-wise + OC + NC', 'direction', B + 'checkmark', B + 'checkmark')]
TAG = {'local_lda': 'Loc', 'shrink_dp': 'Gap', 'eb_shrink': 'EB', 'shrink_spec': 'DW', 'eb_shrink_oc': 'EBOC',
       'privfuse_oc_nodp': 'NoNC', 'privfuse_oc': 'Full'}


def main():
    two = T.two_class_sites('../02_Code/features/tcga_biomedclip.npz')
    res = {}
    for key, v6, eb in (('FI', 'fi_v6.csv', 'eb_fi.csv'), ('CA', 'ca_v6.csv', 'eb_ca.csv'), ('TC', 'tc_v6.csv', 'eb_tc.csv')):
        a = T.read(M / v6); e = T.read(M / eb)
        d = pd.concat([a[T.KEY + ['method', 'bacc']], e[T.KEY + ['method', 'bacc']]])
        d = d[d.method.isin([m for m, *_ in ARMS])]
        if key == 'TC':
            d = d[d.center.isin(two)]
        for b in ('16', '64'):
            mean, sd = T.site_stats(d, b, 'bacc')
            res[(key, b)] = (mean['AVG'] * 100, sd['AVG'] * 100)
    cols = [(k, b) for k in ('FI', 'CA', 'TC') for b in ('16', '64')]
    best = {c: res[c][0].max() for c in cols}
    L = [B + 'begin{table*}[t]', B + 'centering',
         B + 'caption{Component analysis of shift-aware fusion ($' + B + 'varepsilon=1$; BACC in ' + B + '%, mean $' + B
         + 'pm$ standard deviation over 20 runs). All arms use the same features, private packets, classifier and covariance '
         'estimate. Weights: per-class gap-based scalar, hierarchical (empirical-Bayes) scalar that pools the shift variance '
         'across classes, or direction-wise. OC: common-mode offset correction. NC: privacy-noise variance in the weights. '
         'TCGA-CRC-DX: the ' + str(len(two)) + ' institutions whose test set contains both classes. The best result in each '
         'column is in bold.}' + B + 'label{tab:ablation}',
         B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{3pt}',
         B + 'resizebox{' + B + 'textwidth}{!}{%', B + 'begin{tabular}{lccc' + 'c' * 6 + '}', B + 'toprule',
         'Arm & Weights & OC & NC & ' + B + 'multicolumn{2}{c}{Fed-ISIC2019} & ' + B + 'multicolumn{2}{c}{Camelyon17} & '
         + B + 'multicolumn{2}{c}{TCGA-CRC-DX}' + B + B,
         B + 'cmidrule(lr){5-6}' + B + 'cmidrule(lr){7-8}' + B + 'cmidrule(lr){9-10}',
         ' & & & & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$' + B + B, B + 'midrule']
    mac = []
    for m, name, wts, oc, nc in ARMS:
        cells = []
        for c in cols:
            v, s = res[c][0].loc[m], res[c][1].loc[m]
            t = f'{v:.2f} $' + B + f'pm$ {s:.2f}'
            cells.append(B + 'textbf{' + t + '}' if abs(v - best[c]) < 1e-9 else t)
            mac.append(f'{B}newcommand{{{B}kC{TAG[m]}{c[0]}{ {"16": "Sixteen", "64": "SixtyFour"}[c[1]] }}}{{{v:.2f}}}')
        L.append((B + 'rowcolor{oursbg}' if m in ('eb_shrink_oc', 'privfuse_oc') else '') + f'{name} & {wts} & {oc} & {nc} & ' + ' & '.join(cells) + B + B)
        if m == 'local_lda':
            L.append(B + 'midrule')
    L += [B + 'bottomrule', B + 'end{tabular}}', B + 'end{table*}']
    (OUT / 'tab_ablation.tex').write_text('\n'.join(L), encoding='utf-8')
    (OUT / 'numbers_comp.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
    for c in cols:
        print(c, res[c][0].round(2).to_dict())


if __name__ == '__main__':
    main()
