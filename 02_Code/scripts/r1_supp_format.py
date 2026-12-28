"""Reformats the generated tables of the supplement (one style, names of the main paper, BACC in %, points with one decimal).
Values are read from the stored tables only. Output: 04_Outputs/tables/supp_*.tex and numbers_supp_pct.tex."""
import re
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
R = Path(__file__).resolve().parents[2]; G = R / '04_Outputs/tables'; O = R / '04_Outputs/results'
def pc(x, s=100, d='0.1'):
    v = (Decimal(x) * s).quantize(Decimal(d), ROUND_HALF_UP); v = abs(v) if v == 0 else v
    return f'$-{abs(v)}$' if v < 0 else f'{v}'
FR = re.compile(r'[+-]?\d\.\d{3}(?!\d)')
conv = lambda c: FR.sub(lambda m: pc(m.group(0)), c)
def rows(f, keepbold=False):
    t = f.read_text(encoding='utf8'); body = t[t.index('\\toprule'):t.index('\\bottomrule')]; out = []
    for l in body.replace('\\midrule\\multicolumn', '\\multicolumn').splitlines():
        l = l.strip()
        if l.startswith('\\multicolumn') and '&' not in l: out.append([re.search(r'\\emph\{(.*)\}\}', l).group(1)])
        elif '&' in l: out.append([c.strip() for c in re.sub(r'\\\\.*$', '', l).split('&')])
    return out
NAME = {'DPPL-style cosine': 'DPPL', 'Global DP prototypes (LDA)': 'Global-DP', 'Global DP prototypes': 'Global-DP', 'Count-weighted fusion': 'FedProto-style', 'FedProto-DP': 'FedProto-style',
 'Per-peer similarity weighting': 'FedFomo-style', 'Peer-Weight': 'FedFomo-style', 'Scalar gap-based shrinkage': 'Scalar-Shrink', 'PrivFuse (proposed)': 'PrivFuse', 'PrivFuse (LDA)': 'PrivFuse', 'PrivFuse v6 (LW)': 'PrivFuse',
 'PrivFuse (ours)': 'PrivFuse', 'EB-Shrink (ours)': 'EB-Shrink', 'EB-Shrink+OC (ours)': 'EB-Shrink+OC', 'PrivFuse + audit gate': 'PrivFuse with audit gate', 'RiskCoupled v5 + gate': 'RiskCoupled with audit gate',
 'Pooled LR (non-private ref.)': 'Pooled LR (not private)', 'Local LDA (LW)': 'Local LDA', 'Local LDA (isotropic)': 'Local LDA, isotropic', 'Inverse-variance fusion (no shift)': 'Inverse-variance fusion',
 'PrivFuse (adaptive covariance)': 'PrivFuse, adaptive covariance', 'PrivFuse-or-local (post-release decision)': 'Share-or-local, after release', 'PrivFuse-or-local (pre-release decision)': 'Share-or-local, before release',
 'Oracle scalar fusion$^\\dagger$': 'Oracle scalar fusion$^{\\dagger}$', 'Oracle spectral fusion$^\\dagger$': 'Oracle direction-wise fusion$^{\\dagger}$', 'Ensemble LR + PrivFuse': 'Ensemble of Local LR and PrivFuse', 'Ensemble LR + local LDA': 'Ensemble of Local LR and Local LDA',
 'Anchored LR (local LDA prior)': 'Anchored LR, local prior', 'Anchored LR (PrivFuse prior)': 'Anchored LR, PrivFuse prior', 'DP-FedAvg (global head)': 'DP-FedAvg, global head', 'DP-FedAvg + local fine-tuning': 'DP-FedAvg+FT',
 'Scalar shrinkage (DP-aware)': 'Scalar-Shrink', 'Scalar shrinkage (DP-unaware)': 'Scalar-Shrink without $V$', 'Spectral shrinkage': 'Direction-wise', 'Spectral shrinkage (DP-unaware)': 'Direction-wise without $V$', 'PrivFuse w/o DP variance': 'PrivFuse without $V$', 'Offset-corrected peer prototypes': 'Corrected peer prototypes only',
 'Camelyon17-WILDS': 'Camelyon17'}
nm = lambda x: NAME.get(x.strip(), x.strip())
def put(name, cap, lab, spec, head, body, note='', size='\\footnotesize', sep='4pt'):
    b = []
    for r in body: b.append(('\\midrule\n' if b and b[-1] and not r[0].startswith('!') and len(r) == 1 else '') + (f'\\multicolumn{{{len(re.sub(chr(64)+"{.*?}","",spec))}}}{{l}}{{\\emph{{{r[0].lstrip("!")}}}}}\\\\' if len(r) == 1 else ' & '.join(r) + '\\\\'))
    n = f'\n\n\\smallskip\n\\parbox{{0.96\\textwidth}}{{\\scriptsize {note}}}' if note else ''
    (G / f'supp_{name}.tex').write_text(f'\\begin{{table}}[!htbp]\n\\centering\n\\caption{{{cap}}}\\label{{{lab}}}\n{size}\\setlength{{\\tabcolsep}}{{{sep}}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n' + '\n'.join(head) + '\n\\midrule\n' + '\n'.join(b) + f'\n\\bottomrule\n\\end{{tabular}}{n}\n\\end{{table}}\n', encoding='utf8', newline='\n')
V6, V7 = O / 'v6/analysis', O / 'v7/analysis'
AF = 'Method & A & B & C & D & E & F & Mean\\\\'
def bold(b, cols, skip=()):
    for j in cols:
        v = [(float(re.sub(r'[^\d.]', '', r[j].split('(')[0]) or 0), i) for i, r in enumerate(b) if len(r) > j and r[0] not in skip]
        m = max(v)[0]
        for x, i in v:
            if x == m: b[i][j] = f'\\textbf{{{b[i][j]}}}'
    return b
SET = '$\\varepsilon=1$, $n_b=64$'
for enc, fn, lab, cap in (('primary', 'table_primary_biomedclip', 'tab:primary', f'BACC (\\%) at the six Fed-ISIC2019 centers with BiomedCLIP features ({SET}).'), ('primary_clip', 'table_primary_clipl14', 'tab:primary_clip', f'BACC (\\%) at the six Fed-ISIC2019 centers with CLIP ViT-L/14 features ({SET}).')):
    b = [[nm(r[0])] + [conv(c) for c in r[1:]] for r in rows(V6 / f'{fn}.tex')[1:]]
    put(enc, cap, lab, 'lccccccc', [AF], bold(b, range(1, 8), ('Pooled LR (not private)',)), 'Mean over 20 runs. The best result among the private and local methods is in bold. Pooled LR uses the raw records of all centers and is only a reference.')
# bootstrap: transpose
b = rows(V6 / 'table_bootstrap_ci.tex'); n = [re.search(r'=(\d+)', c).group(1) for c in b[0][1:]]
put('bootstrap', 'Difference in BACC (points) between PrivFuse and five other methods at each Fed-ISIC2019 center, with 95\\% bootstrap intervals over test images.', 'tab:boot', '@{}lccccc@{}',
    ['Center (test images) & Local LDA & Global-DP & FedProto-style & Local LR & DPPL\\\\'], [[f'{"ABCDEF"[j]} ({n[j]})'] + [conv(r[j + 1]) for r in b[1:]] for j in range(6)], f'{SET}, 2000 draws. The intervals describe the uncertainty of the test sample at one center and not the variation between centers.', sep='3pt')
b = [[nm(r[0])] + [conv(c) for c in r[1:]] for r in rows(V6 / 'table_ablation.tex')[1:]]
put('ablation', 'Ablation of the fusion rule on Fed-ISIC2019: mean BACC (\\%) over six centers.', 'tab:ablation', 'lccccccccc', [' & \\multicolumn{3}{c}{$\\varepsilon=1$} & \\multicolumn{3}{c}{$\\varepsilon=4$} & \\multicolumn{3}{c}{$\\varepsilon=\\infty$}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}\\cmidrule(lr){8-10}', 'Method, $n_b$' + ' & 16 & 64 & 256' * 3 + '\\\\'], bold(b, range(1, 10)), '“Without $V$” means that the privacy-noise variance is not used in the weights. BiomedCLIP features, 20 runs.'.replace('“', '``').replace('”', "''"))
NB = ' & '.join(['$\\varepsilon$'] + [f'$n_b={x}$' for x in (16, 32, 64, 128, 256)] + ['all data']) + '\\\\'
def grid(f, lab, name, cap, titles, note):
    k = iter(titles); b = [[('' if i else '!') + next(k)] if len(r) == 1 else [r[0]] + [conv(c) for c in r[1:]] for i, r in enumerate(rows(f)[1:])]
    put(name, cap, lab, 'lcccccc', [NB], b, note)
grid(V6 / 'table_dev3_ensemble.tex', 'tab:ens', 'ensemble', 'Gain in BACC (points) of the ensemble of Local LR and PrivFuse on Fed-ISIC2019.', ['Compared to the ensemble of Local LR and Local LDA', 'Compared to Local LR'], 'Number of centers with a gain (of six) in parentheses. BiomedCLIP features, 20 runs.')
grid(V6 / 'table_camelyon_grid.tex', 'tab:camelyon', 'camgrid', 'Gain in BACC (points) of PrivFuse on Camelyon17 with record-level privacy.', ['Compared to Local LDA', 'Compared to Local LR'], 'Number of hospitals with a gain (of five) in parentheses. Mean over 20 runs.')
grid(V7 / 'table_v7_grid_FI.tex', 'tab:v7gridFI', 'v7grid', 'Difference in BACC (points) to Local LR on Fed-ISIC2019 for the adaptive-covariance variant.', ['Always sharing (adaptive variant of PrivFuse)', 'Share-or-local rule after the release'], 'BiomedCLIP features, mean over six centers and 20 runs.')
b = []
for r in rows(V6 / 'table_clinical.tex')[1:]: b.append([nm(r[0]), conv(r[1]), conv(r[2])] + [('--' if c == '--' else pc(c, 1, '0.01')) for c in r[3:5]] + [conv(r[5]), conv(r[6])])
put('clinical', f'Secondary metrics on Fed-ISIC2019 ({SET}).', 'tab:clinical', 'lcccccc', [' & BACC & Macro-F1 & Macro- & & \\multicolumn{2}{c}{Melanoma (\\%)}\\\\', '\\cmidrule(lr){6-7}', 'Method & (\\%) & (\\%) & AUROC & ECE & Sensitivity & Specificity\\\\'], b, 'Mean over six centers and 20 runs. ECE: expected calibration error with 15 bins, which is not defined for the cosine rule of DPPL. DP-FedAvg uses 30 rounds with the same privacy budget.')
b = []
for r in rows(V6 / 'table_ext.tex')[1:]:
    c, e = re.match(r'(.*), \$\\varepsilon\$=(\d)', r[0]).groups()
    c = {'Anchored LR: PrivFuse prior $-$ local prior': 'Anchored LR: PrivFuse prior $-$ local prior', 'Anchored LR (PrivFuse prior) $-$ local LR': 'Anchored LR $-$ Local LR', 'DP-FedAvg+FT $-$ local LR': 'DP-FedAvg+FT $-$ Local LR', 'Anchored LR (PrivFuse prior) $-$ DP-FedAvg+FT': 'Anchored LR $-$ DP-FedAvg+FT'}[c]
    b.append([c, e] + [conv(x) for x in r[2 - 1:]])
put('ext', 'Discriminative alternatives on Fed-ISIC2019: differences in mean BACC (points).', 'tab:ext', '@{}llcccccc@{}', ['Comparison & ' + NB.replace('$n_b=16$', '16').replace('$n_b=32$', '32').replace('$n_b=64$', '64').replace('$n_b=128$', '128').replace('$n_b=256$', '256').replace('all data', 'all')], b, 'Columns: number of local samples $n_b$. Anchored LR uses the PrivFuse prior unless stated otherwise. BiomedCLIP features, 20 runs.')
S = {'absent=0.01': ('Prior mass of unobserved classes', '0.01'), 'absent=0.2': ('Prior mass of unobserved classes', '0.2'), 'cov=iso': ('Covariance', 'isotropic'), 'cov=lw': ('', ''), 'cov=oas': ('Covariance', 'OAS'), 'C=0.1': ('Regularization $C$', '0.1'), 'C=1': ('', ''), 'C=10': ('Regularization $C$', '10'), 'C=innerCV': ('Regularization $C$', 'inner cross-validation'),
     'delta=1e-06': ('$\\delta$', '$10^{-6}$'), 'delta=1e-08': ('$\\delta$', '$10^{-8}$'), **{f'peers={i}': ('Number of peers', str(i)) for i in range(1, 5)}, 'peers=5': None}
b, cur = [], None
for r in rows(V6 / 'table_sensitivity.tex')[1:]:
    m, s = r[0].split(': '); m = nm(m)
    if S[s] is None: continue
    if m != cur: b.append([('' if b else '!') + m]); cur = m; at = len(b)
    row = [*S[s], *[conv(c) for c in r[1:]]]
    if S[s][0] == '': b.insert(at, ['Default setting', ''] + row[2:])
    else: b.append(row)
put('sensitivity', 'Sensitivity to one setting at a time on Fed-ISIC2019: mean BACC (\\%).', 'tab:sens', 'llcccc', [' & & \\multicolumn{2}{c}{$\\varepsilon=1$} & \\multicolumn{2}{c}{$\\varepsilon=4$}\\\\', '\\cmidrule(lr){3-4}\\cmidrule(lr){5-6}', 'Setting & Value & $n_b=16$ & $n_b=64$ & $n_b=16$ & $n_b=64$\\\\'], b, 'Defaults: Ledoit--Wolf covariance, prior mass 0.05, $\\delta=10^{-5}$, five peers, $C=1$. BiomedCLIP features, 20 runs.')
b = [[nm(r[0])] + [conv(c) for c in r[1:]] for r in rows(V6 / 'table_camelyon_primary.tex')[1:]]
put('camprimary', f'BACC (\\%) at the five Camelyon17 hospitals with record-level privacy ({SET}).', 'tab:camelyon_primary', 'lcccccc', ['Method & A & B & C & D & E & Mean\\\\'], bold(b, range(1, 7)), 'Mean over 20 runs. The best result in each column is in bold.')
SN = {'Scalar plug-in (DP-aware)': 'Scalar', 'Scalar plug-in (DP-unaware)': 'Scalar, without $V$', 'Inverse-variance (no shift)': 'Inverse-variance (ignores shift)', 'Spectral, LW, proportional shift': 'Direction-wise, proportional', 'Spectral, LW, own-gap shift': 'Direction-wise, own gap', 'Spectral, LW, shared shift profile': 'Direction-wise, shared profile',
      'Spectral, isotropic cov.': 'Direction-wise, isotropic, proportional', 'Spectral, isotropic, shared profile': 'Direction-wise, isotropic, shared profile', 'Spectral, true $\\Sigma$, proportional': 'Direction-wise, true $\\Sigma$, proportional', 'Spectral, true $\\Sigma$, shared profile': 'Direction-wise, true $\\Sigma$, shared profile', 'Oracle scalar': 'Oracle scalar', 'Oracle spectral': 'Oracle direction-wise'}
q = [[SN[r[0]]] + [pc(c, 1, '0.01') for c in r[1:]] for r in rows(V7 / 'table_sim.tex')[2:]]
g = lambda f: [r for r in q if f(r[0])]
put('sim', 'Simulated risk relative to the local mean (lower is better).', 'tab:sim', 'lcccc', [' & \\multicolumn{2}{c}{Euclidean risk} & \\multicolumn{2}{c}{Risk in the LDA metric}\\\\', '\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}', 'Estimator & Shared & Class-specific & Shared & Class-specific\\\\'],
    [['!Estimated from the data']] + g(lambda x: 'true' not in x and 'Oracle' not in x) + [['True covariance, estimated shift']] + g(lambda x: 'true' in x) + [['Oracle (true covariance and shift)']] + g(lambda x: 'Oracle' in x), 'Average over all configurations with a site shift. Shared: all classes shift in one direction. Class-specific: each class has its own direction. The labels proportional, own gap and shared profile describe how the shift is divided among the directions.')
b = [[nm(r[0])] + [conv(c) for c in r[1:]] for r in rows(V7 / 'table_v7_primary_FI.tex')[1:]]
put('v7primary', f'BACC (\\%) of the adaptive-covariance variant and other fusion rules on Fed-ISIC2019 ({SET}).', 'tab:v7primFI', 'lccccccc', [AF], bold(b, range(1, 8), [r[0] for r in b if 'dagger' in r[0]]), '$^{\\dagger}$Weights computed from the class means of the test set. These rows are diagnostic and cannot be used in practice, and they are excluded from the bold marks. Mean over 20 runs.')
b = [[nm(r[0]), conv(r[1]), conv(r[2]), r[3] if r[0] != 'Local LR' else '--'] for r in rows(V7 / 'table_v7_summary_TC.tex')[1:]]
put('v7tcga', f'BACC (\\%) over all 23 TCGA-CRC-DX sites ({SET}).', 'tab:v7sumTC', 'lccc', ['Method & Mean & Median & Sites above Local LR\\\\'], b, '$^{\\dagger}$Weights computed from the class means of the test set; not usable in practice. Mean over 20 runs.')
b = sorted(rows(V7 / 'table_cluster.tex')[1:], key=lambda r: (r[0], {'16': 0, '64': 1, 'all': 2}[r[1]]))
put('cluster', 'BACC (\\%) with and without an effective local sample size that accounts for patient clustering ($\\varepsilon=1$).', 'tab:cluster', 'lcccccc', [' & & & \\multicolumn{2}{c}{PrivFuse} & \\multicolumn{2}{c}{Adaptive variant}\\\\', '\\cmidrule(lr){4-5}\\cmidrule(lr){6-7}', 'Dataset & $n_b$ & Local LR & Original & Clustering & Original & Clustering\\\\'], [[nm(r[0]) if r[1] == '16' else '', r[1]] + [conv(c) for c in r[2:]] for r in b], 'Mean over institutions and 20 runs. TCGA-CRC-DX: all 23 sites.')
b = [[nm(r[0])] + [conv(c) for c in r[1:]] for r in rows(V7 / 'table_attribution.tex')[1:]]
put('attribution', f'Separation of the effects of sharing and of the covariance estimate ({SET}).', 'tab:attrib', '@{}lccccccccc@{}', [' & \\multicolumn{5}{c}{BACC (\\%)} & \\multicolumn{2}{c}{Fusion effect} & \\multicolumn{2}{c}{Covariance effect}\\\\', '\\cmidrule(lr){2-6}\\cmidrule(lr){7-8}\\cmidrule(lr){9-10}', ' & Local & Local & Fused & Fused & Local & & & Local & Fused\\\\', 'Dataset & LW & Iso & LW & Iso & LR & LW & Iso & prototypes & prototypes\\\\'], b, 'LW: Ledoit--Wolf covariance. Iso: isotropic covariance. The effects are given in points of BACC and estimated by a mixed model with a random intercept for each institution. Their intervals are given in the text.')
b = [[r[0], pc(r[1], 1, '0.001'), pc(r[2], 1, '0.001'), pc(r[3], 1, '0.0001')] for r in rows(V7 / 'table_ratio.tex')[1:]]
put('ratio', 'Exact conditional risk of the truncated ratio estimator (Lemma~\\ref{lem:ratio}).', 'tab:ratio', 'cccc', ['$N/\\sqrt V$ & Probability of passing & Exact risk / first-order risk & Bias coefficient of $m$\\\\'], b, '$d=64$, $\\|m\\|^2=0.85$, $\\tau=3\\sqrt V$. The first-order risk is $V(d+\\|m\\|^2)/N^2$.')
# per-institution tables: one line per method, BACC and MCC separately
def client(src, key, n, ds, who):
    t = (G / src).read_text(encoding='utf8'); L = [l for l in t[t.index('\\midrule'):].splitlines() if l.count('&') > 5]; P = {'BACC': [], 'MCC': []}
    for i in range(0, len(L), 2):
        a, s = ([c.strip().rstrip('\\').strip() for c in x.replace('\\rowcolor{oursbg}', '').split('&')] for x in L[i:i + 2]); name = nm(re.sub(r'\\multirow\{.*?\}\{.*?\}\{.*?\}', '', a[1]).strip())
        if i in (0, len(L) // 2):
            for k in P: P[k].append([('' if i else '!') + f'$n_b={64 if i else 16}$'])
        def cell(j, d):
            m = re.search(r'\d+\.\d+|-\d', a[j]); neg = '-' in a[j]; v = re.search(r'\d+\.\d+', a[j]).group(0); sd = re.search(r'\d+\.\d+', s[j]).group(0)
            o = (f'{pc(("-" if neg else "") + v, 1, d)}' + f' ({pc(sd, 1, d)})'); return f'\\textbf{{{o}}}' if 'textbf' in a[j] else o
        P['BACC'].append([name] + [cell(j, '0.1') for j in range(2, 2 + n)]); P['MCC'].append([name] + [cell(j, '0.01') for j in range(2 + n, 2 + 2 * n)])
    for k in P:
        put(f'{key}_{k.lower()}', f'{k}{" (" + chr(92) + "%)" if k == "BACC" else ""} at each {ds} {who} ($\\varepsilon=1$).', f'tab:{key}{"" if k == "BACC" else "mcc"}', '@{}l' + 'c' * n + '@{}', ['Method & ' + ' & '.join('ABCDEF'[:n - 1]) + ' & Mean\\\\'], P[k], 'Standard deviation over 20 runs in parentheses. The best result in each column is in bold.', sep='3pt')
    return P
P = client('tab_fedisic.tex', 'fedisic', 7, 'Fed-ISIC2019', 'center'); client('tab_camelyon.tex', 'camelyonclients', 6, 'Camelyon17', 'hospital')
A = {r[0]: r[1:] for r in P['BACC'][10:] if len(r) > 1}
for r in rows(V6 / 'table_primary_biomedclip.tex')[1:]:   # center order C0-C5 = A-F and method names agree
    if nm(r[0]) in A: assert all(abs(float(re.search(r'\d+\.\d', x).group(0)) - float(y) * 100) < .11 for x, y in zip(A[nm(r[0])], r[1:])), (r, A[nm(r[0])])
for r in rows(V7 / 'table_v7_primary_FI.tex')[1:]:
    if nm(r[0]) in A: assert all(abs(float(re.search(r'\d+\.\d', x).group(0)) - float(y) * 100) < .11 for x, y in zip(A[nm(r[0])], r[1:])), (r, A[nm(r[0])])
print('center order and method names verified for', [k for k in A])
clean = lambda x: re.sub(r'\s*\((AAAI|ICLR|FL-ICML)\d+\)|\\rowcolor\{oursbg\}', '', x).strip()
def two(c): return re.sub(r'\d+\.\d\d(?!\d)', lambda m: pc(m.group(0), 1), c)
b = [[nm(clean(r[0]))] + [two(c) if j in (0, 1, 3, 4) else c for j, c in enumerate(r[1:])] for r in rows(G / 'tab_tcga.tex') if re.search(r'\d\.\d\d', ''.join(r))]
put('tcga', 'Performance on TCGA-CRC-DX with two endpoints ($\\varepsilon=1$).', 'tab:tcga', '@{}lcccccc@{}', [' & \\multicolumn{3}{c}{$n_b=16$} & \\multicolumn{3}{c}{$n_b=64$}\\\\', '\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}', ' & 23 sites & \\multicolumn{2}{c}{10 two-class sites} & 23 sites & \\multicolumn{2}{c}{10 two-class sites}\\\\', '\\cmidrule(lr){2-2}\\cmidrule(lr){3-4}\\cmidrule(lr){5-5}\\cmidrule(lr){6-7}', 'Method & BACC (\\%) & BACC (\\%) & MCC & BACC (\\%) & BACC (\\%) & MCC\\\\'], b, 'The endpoint over all 23 sites was specified in advance. At the 13 sites whose test set contains one class, BACC equals the recall of this class. The endpoint over the 10 sites with both classes measures discrimination and was added after the results had been seen. Standard deviation over 20 runs in parentheses. The best result in each column is in bold.')
b = [[nm(clean(r[0]))] + [two(c) if j < 2 else c for j, c in enumerate(r[1:])] for r in rows(G / 'tab_robust.tex')[1:]]
put('robust', 'Robustness of the eleven methods of the first submission over six settings ($\\varepsilon=1$).', 'tab:robust', 'lccccc', [' & \\multicolumn{2}{c}{Gap to the best method} & Below & Worst & Median rank\\\\', '\\cmidrule(lr){2-3}', 'Method & Mean & Largest & Local LR (\\%) & institution & (range)\\\\'], b, 'The six settings are three datasets with 16 and 64 local samples. Gap and worst institution are given in points of BACC. Below Local LR: share of all pairs of institution and run. Worst institution: lowest mean difference to Local LR. TCGA-CRC-DX: 10 sites with both classes; the gaps in parentheses use all 23 sites.')
b = [[nm(clean(r[0]))] + [two(c) if j in (0, 2, 4, 6) else c.replace('\\%', '') for j, c in enumerate(r[1:])] for r in rows(G / 'tab_stad.tex')[2:]]
put('stad', 'External cohort TCGA-STAD: results of the frozen analysis ($\\varepsilon=1$).', 'tab:stad', '@{}lcccccccc@{}', [' & \\multicolumn{4}{c}{$n_b=16$} & \\multicolumn{4}{c}{$n_b=64$}\\\\', '\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}', ' & \\multicolumn{2}{c}{5 two-class sites} & 12 sites & Harmed & \\multicolumn{2}{c}{5 two-class sites} & 12 sites & Harmed\\\\', 'Method & BACC (\\%) & MCC & BACC (\\%) & (\\%) & BACC (\\%) & MCC & BACC (\\%) & (\\%)\\\\'], b, 'Global models use the packets of all sites, as planned. Harmed: share of the five sites with a lower BACC than Local LR. Standard deviation over 20 runs in parentheses. The best result in each column is in bold.', sep='3pt')
b, eps, g0 = [], '', ''
for r in rows(G / 'tab_r1loo.tex')[1:]:
    if len(r) == 1: eps = r[0]; continue
    if (eps, r[0]) != g0: b.append([('' if b else '!') + f'{r[0]}, {eps}']); g0 = (eps, r[0])
    b.append([{'Peers': 'Peers only', 'All': 'All packets'}[r[1]], r[2]] + r[3:])
put('r1loo', 'Difference in BACC (points) between EB-Shrink+OC and three global models, with 95\\% bootstrap intervals.', 'tab:r1loo', '@{}llccccc@{}', ['Global model uses & $n_b$ & Development & Fed-ISIC2019 & Camelyon17 & TCGA-CRC-DX & TCGA-STAD\\\\'], b, 'Positive values favor EB-Shrink+OC. All packets: the global model also uses the packet of the target, which is computed from its full training set. Development: 21 institutions. TCGA-STAD: five institutions.', size='\\scriptsize', sep='2.5pt')
# TCGA-STAD by site and offset reliability (values from the first version of the supplement)
B = G; q = [r for r in rows(B / 'stad.tex') if re.fullmatch('[A-Z][A-Z0-9]', r[0])]; b = []
for i, n in enumerate((16, 64)):
    b.append([('' if i else '!') + f'$n_b={n}$'])
    for r in q: x = r[4 + 6 * i:10 + 6 * i]; b.append([r[0] + ('$^{\\ast}$' if 'check' in r[3] else ''), r[1], r[2]] + x[:5] + [x[5].replace('+', '')])
assert len(q) == 12
put('stadsites', 'External cohort TCGA-STAD: BACC (\\%) at each site ($\\varepsilon=1$).', 'tab:stadsites', '@{}lcccccccc@{}', [' & & Test patients & Local & & Global- & EB-Shrink & & PrivFuse\\\\', 'Site & Patients & MSI / MSS & LR & DPPL & DP & +OC & PrivFuse & $-$ Local LR\\\\'], b, '$^{\\ast}$Both classes in the test set (primary endpoint). At the other sites BACC equals the recall of the single test class. Mean over 20 runs, with the standard deviation for PrivFuse in parentheses. The last column is in points.')
b = []
for r in rows(B / 'offset.tex')[1:]:
    b.append([r[0] if r[1] == '16' else ''] + r[1:6] + [pc(c.strip('$'), 1) for c in r[6:]])
put('offset', 'Signal-to-noise ratio (SNR) of the estimated offset and gain from offset correction ($\\varepsilon=1$).', 'tab:offrel', '@{}lcccccccc@{}', [' & & & \\multicolumn{2}{c}{Median SNR} & Rank correlation & \\multicolumn{3}{c}{Gain (points)}\\\\', '\\cmidrule(lr){4-5}\\cmidrule(lr){7-9}', 'Dataset & $n_b$ & Cases & Independent & Clustered & with the gain & Low SNR & High SNR & All\\\\'], b, 'Case: one institution in one run. Independent and clustered: variance of the offset under independent samples and under patient clustering. Low and high SNR: lowest and highest third of the cases. The $p$ values treat the cases as independent and are therefore too small.', sep='3pt')
# numbers used in the text: fractions -> percentage points / %, two decimals -> one
s = (G / 'number_files.txt').read_text(encoding='utf8'); L = ['% generated by r1_supp_format.py', '\\makeatletter']
for f in dict.fromkeys(re.findall(r'\\input\{([^}]*numbers[^}]*)\}', s)):
    if 'supp_pct' in f: continue
    for a, v in re.findall(r'\\(?:re)?newcommand\{\\(\w+)\}\{([+-]?\d+\.\d+)\}', (R / f).read_text(encoding='utf8')):
        w = pc(v, 100) if a.startswith('num') else pc(v, 1); L.append(f'\\@namedef{{pt@{a}}}{{{w}}}')
L += ['\\newcommand{\\pt}[1]{\\ifcsname pt@#1\\endcsname\\csname pt@#1\\endcsname\\else\\errmessage{no number #1}\\fi}', '\\makeatother']
(G / 'numbers_supp_pct.tex').write_text('\n'.join(L) + '\n', encoding='utf8', newline='\n'); print(len(L), 'numbers;', len(list(G.glob('supp_*.tex'))), 'tables')
