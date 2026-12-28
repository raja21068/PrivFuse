"""BACC + MCC comparison tables for the KBS-style manuscript (eps=1, n_b in {16, 64}, 20 runs).
Sources are the re-runs in results/kbs/mcc/ (same scripts, seeds and splits as the stored results, with an MCC
column added). Before writing anything, every re-run BACC is checked against the stored BACC."""
from pathlib import Path

import numpy as np
import pandas as pd

R = Path('../04_Outputs/results')
M = R / 'kbs/mcc'
OUT = Path('../04_Outputs/tables')
B = chr(92)
KEY = ['center', 'rep', 'eps', 'budget_label']
METHODS = [('local_lr', 'Local LR', ''), ('local_lda', 'Local LDA', ''),
           ('dppl_cosine', 'DPPL', '(AAAI2025)'), ('count_fusion', 'FedProto-DP', '(AAAI2022)'),
           ('dp_global_lda', 'Global-DP', ''), ('scalar_eb', 'Scalar-Shrink', '(FL-ICML2021)'),
           ('peer_sim', 'Peer-Weight', '(ICLR2021)'), ('dpfedavg_ft', 'DP-FedAvg+FT', '(ICLR2018)'),
           ('privfuse_oc', 'PrivFuse', '(ours)')]
TAG = {'local_lr': 'LR', 'local_lda': 'LDA', 'dppl_cosine': 'DPPL', 'count_fusion': 'Proto', 'dp_global_lda': 'Glob',
       'scalar_eb': 'Shrink', 'peer_sim': 'Peer', 'dpfedavg_ft': 'DPFL', 'privfuse_oc': 'PF'}
BT = {'16': 'Sixteen', '64': 'SixtyFour'}
BASE6 = ['local_lr', 'local_lda', 'dppl_cosine', 'count_fusion', 'dp_global_lda', 'privfuse_oc']
DS = {
    'FI': ([('fi_v6.csv', BASE6), ('fi_v7.csv', ['scalar_eb', 'peer_sim']), ('fi_ext.csv', ['dpfedavg_ft'])],
           [R / 'v6/final/biomedclip_d64.csv', R / 'v7/test/fedisic_biomedclip.csv', R / 'v6/ext/test/main_biomedclip.csv']),
    'CA': ([('ca_v6.csv', BASE6), ('ca_v7.csv', ['scalar_eb', 'peer_sim']), ('ca_ext.csv', ['dpfedavg_ft'])],
           [R / 'v6/camelyon/record.csv', R / 'v7/test/camelyon.csv', R / 'kbs/camelyon_ext.csv']),
    'TC': ([('tc_v6.csv', BASE6), ('tc_v7.csv', ['scalar_eb', 'peer_sim']), ('tc_ext.csv', ['dpfedavg_ft'])],
           [R / 'kbs/tcga_v6.csv', R / 'v7/test/tcga.csv', R / 'kbs/tcga_ext.csv']),
}


def read(p):
    d = pd.read_csv(p)
    d['budget_label'] = d.budget_label.astype(str)
    return d[(d.eps == 1.0) & d.budget_label.isin(['16', '64'])]


def load(key):
    parts, checks = [], []
    for (fn, keep), old in zip(*DS[key]):
        new = read(M / fn); new = new[new.method.isin(keep)]
        ref = read(old); ref = ref[ref.method.isin(keep)]
        mm = new.merge(ref, on=KEY + ['method'], suffixes=('', '_old'))
        assert len(mm) == len(new) == len(ref), (key, fn, len(mm), len(new), len(ref))
        checks.append(float((mm.bacc - mm.bacc_old).abs().max()))
        parts.append(new[KEY + ['method', 'bacc', 'mcc']])
    return pd.concat(parts), checks


def site_stats(d, budget, metric):
    s = d[d.budget_label == budget]
    mean = s.groupby(['method', 'center'])[metric].mean().unstack()
    sd = s.groupby(['method', 'center'])[metric].std().unstack()
    avg = s.groupby(['method', 'rep', 'center'])[metric].mean().groupby(['method', 'rep']).mean()
    mean['AVG'] = avg.groupby('method').mean(); sd['AVG'] = avg.groupby('method').std()
    return mean, sd


def big_table(d, letters, title, label):
    cols = None
    L = []
    for bi, b in enumerate(('16', '64')):
        mb, sb = site_stats(d, b, 'bacc'); mm, sm = site_stats(d, b, 'mcc')
        mb, sb = mb * 100, sb * 100
        cols = list(mb.columns)
        if bi == 0:
            n = len(cols)
            L += [B + 'begin{table*}[t]', B + 'centering',
                  B + 'caption{Classification performance comparison on ' + title + ' ($' + B + 'varepsilon=1$, $' + B
                  + 'delta=10^{-5}$). BACC in \\%; standard deviations over 20 runs in parentheses. The best result in '
                  'each column is in bold. All baselines are re-implemented on the same frozen features and private '
                  'packets.}' + B + 'label{' + label + '}',
                  B + 'scriptsize', B + 'setlength{' + B + 'tabcolsep}{2.6pt}',
                  B + 'resizebox{' + B + 'textwidth}{!}{%', B + 'begin{tabular}{ll' + 'c' * (2 * n) + '}', B + 'toprule',
                  'Local data & Methods & ' + B + 'multicolumn{' + str(n) + '}{c}{BACC (\\%)} & ' + B + 'multicolumn{'
                  + str(n) + '}{c}{MCC}' + B + B,
                  B + 'cmidrule(lr){3-' + str(2 + n) + '}' + B + 'cmidrule(lr){' + str(3 + n) + '-' + str(2 + 2 * n) + '}',
                  ' & & ' + ' & '.join(letters + ['AVG'] + letters + ['AVG']) + B + B]
        L.append(B + 'midrule')
        meths = [m for m in METHODS if m[0] in mb.index]
        best_b, best_m = mb.loc[[m[0] for m in meths]].max(), mm.loc[[m[0] for m in meths]].max()
        for i, (m, name, venue) in enumerate(meths):
            first = B + 'multirow{' + str(2 * len(meths)) + '}{*}{$n_b=' + b + '$}' if i == 0 else ''
            vals, sds = [], []
            for mean, sd, best, f in ((mb, sb, best_b, '{:.2f}'), (mm, sm, best_m, '{:.2f}')):
                for c in cols:
                    v = mean.loc[m, c]; s = f.format(v)
                    vals.append(B + 'textbf{' + s + '}' if abs(v - best[c]) < 1e-12 else s)
                    sds.append('(' + f.format(sd.loc[m, c]) + ')')
            L.append(f'{first} & {name} & ' + ' & '.join(vals) + B + B)
            L.append(f' & {venue} & ' + ' & '.join(sds) + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}}', B + 'end{table*}']
    return '\n'.join(L)


def two_class_sites(path):
    z = np.load(path)
    C, T, Y = z['center'], z['official_test'], z['y']
    return [int(c) for c in np.unique(C) if len(np.unique(Y[(C == c) & T])) == 2]


def tcga_table(d):
    two = two_class_sites('../02_Code/features/tcga_biomedclip.npz')
    L = [B + 'begin{table*}[t]', B + 'centering',
         B + 'caption{Classification performance comparison on TCGA-CRC-DX ($' + B + 'varepsilon=1$) with two endpoints. '
         'All sites: pre-specified BACC averaged over all 23 institutions; at the 13 institutions whose test set contains a '
         'single class, BACC equals the recall of that class. Two-class sites: BACC and MCC over the ' + str(len(two)) +
         ' institutions whose test set contains both classes, which measure discrimination (defined post hoc). '
         'Standard deviations over 20 runs in parentheses; the best result in each column is in bold.}' + B + 'label{tab:tcga}',
         B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{5pt}',
         B + 'begin{tabular}{lcccccc}', B + 'toprule',
         ' & ' + B + 'multicolumn{3}{c}{$n_b=16$} & ' + B + 'multicolumn{3}{c}{$n_b=64$}' + B + B,
         B + 'cmidrule(lr){2-4}' + B + 'cmidrule(lr){5-7}',
         ' & All sites & ' + B + 'multicolumn{2}{c}{Two-class sites} & All sites & ' + B + 'multicolumn{2}{c}{Two-class sites}' + B + B,
         B + 'cmidrule(lr){3-4}' + B + 'cmidrule(lr){6-7}',
         'Methods & BACC (\%) & BACC (\%) & MCC & BACC (\%) & BACC (\%) & MCC' + B + B, B + 'midrule']
    dt = d[d.center.isin(two)]
    st = {b: (site_stats(d, b, 'bacc'), site_stats(dt, b, 'bacc'), site_stats(dt, b, 'mcc')) for b in ('16', '64')}
    for m, name, venue in METHODS:
        cells = []
        for b in ('16', '64'):
            for (mean, sd), scale, f in zip(st[b], (100, 100, 1), ('{:.2f}', '{:.2f}', '{:.2f}')):
                v = f.format(mean.loc[m, 'AVG'] * scale) + ' (' + f.format(sd.loc[m, 'AVG'] * scale) + ')'
                if abs(mean.loc[m, 'AVG'] - mean['AVG'].loc[[x for x, *_ in METHODS]].max()) < 1e-12:
                    v = B + 'textbf{' + v + '}'
                cells.append(v)
        L.append(f'{name} {venue} & ' + ' & '.join(cells) + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table*}']
    return '\n'.join(L)


def main():
    mac, rep = [], {}
    put = lambda k, v, f: mac.append(f'{B}newcommand{{{B}k{k}}}{{{f.format(v)}}}')
    data = {}
    for key in DS:
        d, checks = load(key)
        rep[key] = checks
        data[key] = d
        dm = d[d.center.isin(two_class_sites('../02_Code/features/tcga_biomedclip.npz'))] if key == 'TC' else d
        for b in ('16', '64'):
            mb, _ = site_stats(d, b, 'bacc'); mm, _ = site_stats(dm, b, 'mcc')
            for m in mm.index:
                if m in TAG:
                    put(f'M{key}{TAG[m]}{BT[b]}', mm.loc[m, 'AVG'], '{:.2f}')
            if key == 'TC':
                two = two_class_sites('../02_Code/features/tcga_biomedclip.npz')
                bt2, _ = site_stats(d[d.center.isin(two)], b, 'bacc')
                bs1, _ = site_stats(d[~d.center.isin(two)], b, 'bacc')
                for m in bt2.index:
                    if m in TAG:
                        put(f'TwoBacc{TAG[m]}{BT[b]}', bt2.loc[m, 'AVG'] * 100, '{:.2f}')
                        put(f'OneBacc{TAG[m]}{BT[b]}', bs1.loc[m, 'AVG'] * 100, '{:.2f}')
                if b == '16':
                    put('TwoSites', len(two), '{:d}')
            rk = mm.loc[list(TAG)]['AVG'].rank(ascending=False)
            put(f'MRankPF{key}{BT[b]}', int(rk['privfuse_oc']), '{:d}')
    print('max |BACC rerun - stored| per source:', rep)
    assert max(max(v) for v in rep.values()) < 1e-12
    (OUT / 'tab_fedisic.tex').write_text(big_table(data['FI'], list('ABCDEF'), 'Fed-ISIC2019 (clients A--F: six centers)',
                                                   'tab:fedisic'), encoding='utf-8')
    (OUT / 'tab_camelyon.tex').write_text(big_table(data['CA'], list('ABCDE'), 'Camelyon17 (clients A--E: five hospitals)',
                                                    'tab:camelyon'), encoding='utf-8')
    (OUT / 'tab_tcga.tex').write_text(tcga_table(data['TC']), encoding='utf-8')
    (OUT / 'numbers_mcc.tex').write_text('\n'.join(mac) + '\n', encoding='utf-8')
    for key, d in data.items():
        if key == 'TC':
            d = d[d.center.isin(two_class_sites('../02_Code/features/tcga_biomedclip.npz'))]
        for b in ('16', '64'):
            mm, _ = site_stats(d, b, 'mcc')
            print(key, b, mm['AVG'].round(3).sort_values(ascending=False).to_dict())


if __name__ == '__main__':
    main()
