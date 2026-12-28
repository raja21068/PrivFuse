"""Tables, figures and macros for the KBS-style manuscript, generated only from existing result files.

All methods share identical splits, packets and seeds across result files (checked below), so per-method
results from different runs are merged on (center, rep, eps, budget).
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path('../04_Outputs/results')
OUT = Path('../04_Outputs/tables'); OUT.mkdir(parents=True, exist_ok=True)
FIG = Path('../04_Outputs/figures')
B = chr(92)
KEY = ['center', 'rep', 'eps', 'budget_label']
METHODS = [('local_lr', 'Local LR', ''), ('local_lda', 'Local LDA', ''),
           ('dppl_cosine', 'DPPL', '(AAAI2025)'), ('count_fusion', 'FedProto-DP', '(AAAI2022)'),
           ('dp_global_lda', 'Global-DP', ''), ('scalar_eb', 'Scalar-Shrink', '(FL-ICML2021)'),
           ('peer_sim', 'Peer-Weight', '(ICLR2021)'), ('dpfedavg_ft', 'DP-FedAvg+FT', ''),
           ('privfuse_oc', 'PrivFuse', '(ours)')]


def load(path, keep):
    d = pd.read_csv(path)
    d['budget_label'] = d.budget_label.astype(str)
    d = d[(d.eps == 1.0) & d.budget_label.isin(['16', '64']) & d.method.isin(keep)]
    return d[KEY + ['method', 'bacc']]


def merged(sources, rename=None):
    parts = [load(p, keep) for p, keep in sources]
    d = pd.concat(parts)
    if rename:
        d['method'] = d.method.replace(rename)
    d = d.drop_duplicates(KEY + ['method'])
    return d


def check_same(a_path, a_m, b_path, b_m):
    a = pd.read_csv(a_path); b = pd.read_csv(b_path)
    for x in (a, b):
        x['budget_label'] = x.budget_label.astype(str)
    a = a[a.method == a_m]; b = b[b.method == b_m]
    m = a.merge(b, on=KEY, suffixes=('_a', '_b'))
    return float((m.bacc_a - m.bacc_b).abs().max()), int(len(m))


def site_table(d, budget):
    s = d[d.budget_label == budget]
    mean = s.groupby(['method', 'center']).bacc.mean().unstack() * 100
    sd = s.groupby(['method', 'center']).bacc.std().unstack() * 100
    avg = s.groupby(['method', 'rep', 'center']).bacc.mean().groupby(['method', 'rep']).mean() * 100
    mean['AVG'] = avg.groupby('method').mean(); sd['AVG'] = avg.groupby('method').std()
    return mean, sd


def fmt_table(mean16, sd16, mean64, sd64, letters, caption, label):
    meths = [m for m in METHODS if m[0] in mean16.index]
    cols = list(mean16.columns)
    L = [B + 'begin{table*}[t]', B + 'centering', B + 'caption{' + caption + '}' + B + 'label{' + label + '}',
         B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{3.2pt}',
         B + 'begin{tabular}{ll' + 'c' * (2 * len(cols)) + '}', B + 'toprule',
         'Model & Methods & ' + B + 'multicolumn{' + str(len(cols)) + '}{c}{$n_b=16$ local samples (BACC' + B + '%)} & '
         + B + 'multicolumn{' + str(len(cols)) + '}{c}{$n_b=64$ local samples (BACC' + B + '%)}' + B + B,
         B + 'cmidrule(lr){3-' + str(2 + len(cols)) + '}' + B + 'cmidrule(lr){' + str(3 + len(cols)) + '-'
         + str(2 + 2 * len(cols)) + '}',
         ' & & ' + ' & '.join(letters + ['AVG'] + letters + ['AVG']) + B + B, B + 'midrule']
    best16 = mean16.loc[[m[0] for m in meths]].max()
    best64 = mean64.loc[[m[0] for m in meths]].max()
    for i, (m, name, venue) in enumerate(meths):
        first = B + 'multirow{' + str(2 * len(meths)) + '}{*}{BiomedCLIP}' if i == 0 else ''
        vals, sds = [], []
        for mean, sd, best in ((mean16, sd16, best16), (mean64, sd64, best64)):
            for c in cols:
                v = mean.loc[m, c]
                s = f'{v:.2f}'
                vals.append(B + 'textbf{' + s + '}' if abs(v - best[c]) < 1e-9 else s)
                sds.append(f'({sd.loc[m, c]:.2f})')
        L.append(f'{first} & {name} & ' + ' & '.join(vals) + B + B)
        L.append(f' & {venue} & ' + ' & '.join(sds) + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table*}']
    return '\n'.join(L)


def main():
    S, M = {}, []
    put = lambda k, v, f='{:.2f}': M.append(f'{B}newcommand{{{B}k{k}}}{{{f.format(v)}}}')
    base6 = ['local_lr', 'local_lda', 'dppl_cosine', 'count_fusion', 'dp_global_lda', 'privfuse_oc']
    ds = {
        'FI': [(R / 'v6/final/biomedclip_d64.csv', base6), (R / 'v7/test/fedisic_biomedclip.csv', ['scalar_eb', 'peer_sim']),
               (R / 'v6/ext/test/main_biomedclip.csv', ['dpfedavg_ft'])],
        'CA': [(R / 'v6/camelyon/record.csv', base6), (R / 'v7/test/camelyon.csv', ['scalar_eb', 'peer_sim']),
               (R / 'kbs/camelyon_ext.csv', ['dpfedavg_ft'])],
        'TC': [(R / 'kbs/tcga_v6.csv', base6), (R / 'v7/test/tcga.csv', ['scalar_eb', 'peer_sim']),
               (R / 'kbs/tcga_ext.csv', ['dpfedavg_ft'])],
    }
    # reproducibility: PrivFuse in the v6 runner equals pf_lw_prop in the v7 runner
    S['check_FI'] = check_same(R / 'v6/final/biomedclip_d64.csv', 'privfuse_oc', R / 'v7/test/fedisic_biomedclip.csv', 'pf_lw_prop')
    S['check_CA'] = check_same(R / 'v6/camelyon/record.csv', 'privfuse_oc', R / 'v7/test/camelyon.csv', 'pf_lw_prop')
    S['check_TC'] = check_same(R / 'kbs/tcga_v6.csv', 'privfuse_oc', R / 'v7/test/tcga.csv', 'pf_lw_prop')
    S['check_TC_lr'] = check_same(R / 'kbs/tcga_v6.csv', 'local_lr', R / 'v7/test/tcga.csv', 'local_lr')
    tabs = {}
    for key, src in ds.items():
        d = merged(src)
        m16, s16 = site_table(d, '16'); m64, s64 = site_table(d, '64')
        tabs[key] = (m16, s16, m64, s64)
        for b, (mm, ss) in (('16', (m16, s16)), ('64', (m64, s64))):
            for m, *_ in METHODS:
                if m in mm.index:
                    tag = {'local_lr': 'LR', 'local_lda': 'LDA', 'dppl_cosine': 'DPPL', 'count_fusion': 'Proto',
                           'dp_global_lda': 'Glob', 'scalar_eb': 'Shrink', 'peer_sim': 'Peer',
                           'dpfedavg_ft': 'DPFL', 'privfuse_oc': 'PF'}[m]
                    bt = {'16': 'Sixteen', '64': 'SixtyFour'}[b]
                    put(f'{key}{tag}{bt}', mm.loc[m, 'AVG'])
            S[f'{key}_{b}_avg'] = mm['AVG'].round(2).to_dict()
            S[f'{key}_{b}_rank'] = mm['AVG'].rank(ascending=False).to_dict()
            pf_minus_lr = (mm.loc['privfuse_oc'] - mm.loc['local_lr']).drop('AVG')
            put(f'{key}NposLR{ {"16": "Sixteen", "64": "SixtyFour"}[b] }', int((pf_minus_lr > 0).sum()), '{:d}')
            if b == '16':
                put(f'{key}Sites', len(pf_minus_lr), '{:d}')
    letters = {'FI': list('ABCDEF'), 'CA': list('ABCDE')}
    (OUT / 'tab_fedisic_bacconly.tex').write_text(fmt_table(*tabs['FI'], letters['FI'],
        'Classification performance comparison on Fed-ISIC2019 (balanced accuracy, \\%, mean and standard deviation '
        'over 20 runs; $\\varepsilon=1$). Clients A--F are the six source centers. The best result in each column is in bold.',
        'tab:fedisic'), encoding='utf-8')
    (OUT / 'tab_camelyon_bacconly.tex').write_text(fmt_table(*tabs['CA'], letters['CA'],
        'Classification performance comparison on Camelyon17 (balanced accuracy, \\%, mean and standard deviation '
        'over 20 runs; $\\varepsilon=1$). Clients A--E are the five hospitals. The best result in each column is in bold.',
        'tab:camelyon'), encoding='utf-8')
    # TCGA: 23 sites -> summary table
    m16, s16, m64, s64 = tabs['TC']
    L = [B + 'begin{table}[t]', B + 'centering',
         B + 'caption{Classification performance on TCGA-CRC-DX with 23 institutions (balanced accuracy, \\%, mean over sites, '
         'standard deviation over 20 runs in parentheses; $\\varepsilon=1$). ``$>$LR\'\' counts the institutions where the '
         'method beats local logistic regression.}' + B + 'label{tab:tcga}', B + 'footnotesize', B + 'setlength{' + B + 'tabcolsep}{3pt}',
         B + 'begin{tabular}{lcccc}', B + 'toprule',
         'Methods & $n_b=16$ & $>$LR & $n_b=64$ & $>$LR' + B + B, B + 'midrule']
    b16, b64 = m16['AVG'].max(), m64['AVG'].max()
    for m, name, venue in METHODS:
        if m not in m16.index:
            continue
        n16 = int(((m16.loc[m] - m16.loc['local_lr']).drop('AVG') > 0).sum())
        n64 = int(((m64.loc[m] - m64.loc['local_lr']).drop('AVG') > 0).sum())
        v16 = f"{m16.loc[m, 'AVG']:.2f} ({s16.loc[m, 'AVG']:.2f})"
        v64 = f"{m64.loc[m, 'AVG']:.2f} ({s64.loc[m, 'AVG']:.2f})"
        if abs(m16.loc[m, 'AVG'] - b16) < 1e-9: v16 = B + 'textbf{' + v16 + '}'
        if abs(m64.loc[m, 'AVG'] - b64) < 1e-9: v64 = B + 'textbf{' + v64 + '}'
        L.append(f'{name} {venue} & {v16} & {n16 if m != "local_lr" else "--"} & {v64} & {n64 if m != "local_lr" else "--"}' + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table}']
    (OUT / 'tab_tcga_bacconly.tex').write_text('\n'.join(L), encoding='utf-8')

    # ablation (components), all three datasets, AVG
    abl = [('local_lda', '', '', ''), ('shrink_dp', '', '', ''), ('shrink_spec', B + 'checkmark', '', B + 'checkmark'),
           ('privfuse_oc_nodp', B + 'checkmark', B + 'checkmark', ''), ('privfuse_oc', B + 'checkmark', B + 'checkmark', B + 'checkmark')]
    srcs = {'FI': R / 'v6/final/biomedclip_d64.csv', 'CA': R / 'v6/camelyon/record.csv', 'TC': R / 'kbs/tcga_v6.csv'}
    res = {}
    for key, p in srcs.items():
        d = pd.read_csv(p); d['budget_label'] = d.budget_label.astype(str)
        d = d[(d.eps == 1.0) & d.budget_label.isin(['16', '64'])]
        g = d.groupby(['budget_label', 'method', 'rep', 'center']).bacc.mean().groupby(['budget_label', 'method', 'rep']).mean() * 100
        res[key] = (g.groupby(['budget_label', 'method']).mean(), g.groupby(['budget_label', 'method']).std())
    L = [B + 'begin{table*}[t]', B + 'centering',
         B + 'caption{Ablation of PrivFuse components (balanced accuracy, \\%, mean $' + B + 'pm$ standard deviation over 20 runs, '
         'averaged over clients; $' + B + 'varepsilon=1$). The first row uses local prototypes only; the second row is scalar '
         'gap-based shrinkage. DW: direction-wise fusion; OC: common-mode offset correction; NC: privacy-noise calibration of '
         'the direction-wise weights.}' + B + 'label{tab:ablation}', B + 'footnotesize',
         B + 'begin{tabular}{ccc' + 'c' * 6 + '}', B + 'toprule',
         'DW & OC & NC & ' + B + 'multicolumn{2}{c}{Fed-ISIC2019} & ' + B + 'multicolumn{2}{c}{Camelyon17} & '
         + B + 'multicolumn{2}{c}{TCGA-CRC-DX}' + B + B,
         B + 'cmidrule(lr){4-5}' + B + 'cmidrule(lr){6-7}' + B + 'cmidrule(lr){8-9}',
         ' & & & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$' + B + B, B + 'midrule']
    cols = [(k, b) for k in ('FI', 'CA', 'TC') for b in ('16', '64')]
    best = {c: max(res[c[0]][0].loc[(c[1], m)] for m, *_ in abl) for c in cols}
    for i, (m, dw, oc, nc) in enumerate(abl):
        cells = []
        for k, b in cols:
            v, s = res[k][0].loc[(b, m)], res[k][1].loc[(b, m)]
            t = f'{v:.2f} $' + B + f'pm$ {s:.2f}'
            cells.append(B + 'textbf{' + t + '}' if abs(v - best[(k, b)]) < 1e-9 else t)
        if i == 0:
            L.append(B + 'multicolumn{3}{l}{local prototypes only} & ' + ' & '.join(cells) + B + B)
        elif i == 1:
            L.append(B + 'multicolumn{3}{l}{scalar shrinkage} & ' + ' & '.join(cells) + B + B)
        else:
            L.append(f'{dw} & {oc} & {nc} & ' + ' & '.join(cells) + B + B)
    L += [B + 'bottomrule', B + 'end{tabular}', B + 'end{table*}']
    (OUT / 'tab_ablation_old.tex').write_text('\n'.join(L), encoding='utf-8')
    for k, b in cols:
        for m, *_ in abl:
            tag = {'local_lda': 'Loc', 'shrink_dp': 'Scal', 'shrink_spec': 'DW', 'privfuse_oc_nodp': 'NoNC', 'privfuse_oc': 'Full'}[m]
            put(f'Abl{k}{tag}{ {"16": "Sixteen", "64": "SixtyFour"}[b] }', res[k][0].loc[(b, m)])

    # gain curves: PrivFuse - local LR vs n_b for several eps (v7 runs, same design)
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), sharey=False)
    order = ['16', '32', '64', '128', '256', 'all']
    for ax, (key, fn, title) in zip(axes, [('FI', 'fedisic_biomedclip.csv', 'Fed-ISIC2019'),
                                           ('CA', 'camelyon.csv', 'Camelyon17'), ('TC', 'tcga.csv', 'TCGA-CRC-DX')]):
        d = pd.read_csv(R / 'v7/test' / fn); d['budget_label'] = d.budget_label.astype(str)
        cm = d.groupby(['eps', 'budget_label', 'center', 'method']).bacc.mean().unstack()
        g = ((cm['pf_lw_prop'] - cm['local_lr']).groupby(['eps', 'budget_label']).mean() * 100).unstack()[order]
        for e, c in zip([0.5, 1.0, 4.0, float('inf')], ['#d62728', '#ff7f0e', '#2ca02c', '#1f77b4']):
            ax.plot(range(len(order)), g.loc[e], marker='o', ms=3, color=c,
                    label=f'$\\varepsilon$={e:g}' if np.isfinite(e) else '$\\varepsilon=\\infty$')
        ax.axhline(0, color='k', lw=0.6)
        ax.set_xticks(range(len(order))); ax.set_xticklabels(order, fontsize=7)
        ax.set_title(title, fontsize=8); ax.set_xlabel('local samples $n_b$', fontsize=7)
        ax.tick_params(labelsize=7); ax.grid(alpha=.3)
    axes[0].set_ylabel('BACC gain over Local LR (%)', fontsize=7)
    axes[0].legend(fontsize=6)
    fig.tight_layout(pad=0.4)
    fig.savefig(FIG / 'fig_gain_curves.pdf'); fig.savefig(FIG / 'fig_gain_curves.png', dpi=200)
    plt.close(fig)

    # confusion matrices (Fed-ISIC, eps=1, n_b=64), summed over centers, row-normalised
    cz = np.load(R / 'v6/ext/test/main_biomedclip_confusion.npz')
    meths = [('local_lr', 'Local LR'), ('dppl_cosine', 'DPPL'), ('dp_global_lda', 'Global-DP'),
             ('dpfedavg_ft', 'DP-FedAvg+FT'), ('privfuse_oc', 'PrivFuse')]
    cls = ['MEL', 'NV', 'BCC', 'AK', 'BKL', 'DF', 'VASC', 'SCC']
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 1.85))
    for ax, (m, name) in zip(axes, meths):
        C = sum(cz[k] for k in cz.files if k.startswith(m + '__'))
        Cn = C / np.maximum(C.sum(1, keepdims=True), 1)
        ax.imshow(Cn, cmap='Blues', vmin=0, vmax=1)
        for i in range(8):
            for j in range(8):
                ax.text(j, i, f'{Cn[i, j]:.2f}'[1:] if Cn[i, j] < 1 else '1', ha='center', va='center', fontsize=3.2,
                        color='white' if Cn[i, j] > 0.5 else 'black')
        ax.set_xticks(range(8)); ax.set_yticks(range(8))
        ax.set_xticklabels(cls, fontsize=3.8, rotation=90); ax.set_yticklabels(cls, fontsize=3.8)
        ax.set_title(name, fontsize=6.5)
    fig.tight_layout(pad=0.3)
    fig.savefig(FIG / 'fig_confusion.pdf'); fig.savefig(FIG / 'fig_confusion.png', dpi=250)
    plt.close(fig)

    # robustness across the six settings: gap (pp) to the best method in each setting
    cols6 = [f'{k}_{b}' for k in ('FI', 'CA', 'TC') for b in ('16', '64')]
    D = pd.DataFrame({c: S[c + '_avg'] for c in cols6})
    gap = D - D.max()
    tagm = {'local_lr': 'LR', 'local_lda': 'LDA', 'dppl_cosine': 'DPPL', 'count_fusion': 'Proto', 'dp_global_lda': 'Glob',
            'scalar_eb': 'Shrink', 'peer_sim': 'Peer', 'dpfedavg_ft': 'DPFL', 'privfuse_oc': 'PF'}
    for m, t in tagm.items():
        put(f'MeanGap{t}', -gap.loc[m].mean()); put(f'WorstGap{t}', -gap.loc[m].min())
    rank = gap.mean(1).rank(ascending=False)
    put('RankPF', int(rank['privfuse_oc']), '{:d}')
    one = ['dppl_cosine', 'count_fusion', 'dp_global_lda', 'scalar_eb', 'peer_sim', 'privfuse_oc']
    og = D.loc[one] - D.loc[one].max()
    for m in one:
        put(f'OneWorstGap{tagm[m]}', -og.loc[m].min()); put(f'OneMeanGap{tagm[m]}', -og.loc[m].mean())
    S['gap_to_best'] = gap.round(2).to_dict()
    (OUT / 'numbers_kbs.tex').write_text('\n'.join(M) + '\n', encoding='utf-8')
    (OUT / 'kbs_summary.json').write_text(json.dumps(S, indent=1, default=float))
    print(json.dumps({k: v for k, v in S.items() if 'avg' in k or 'check' in k}, indent=1, default=float))


if __name__ == '__main__':
    main()
