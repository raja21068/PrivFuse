"""Per-center 95% bootstrap CIs (resampling official-test records) for primary contrasts.

Uses predictions saved by the primary-setting re-run (which reproduces the final CSV exactly).
For each bootstrap draw of a center's test records, the balanced-accuracy difference is averaged
over the 20 repetitions; the CI therefore reflects test-sample uncertainty for that center.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

CONTRASTS = [('local_lda', 'P1: vs local LDA'), ('dp_global_lda', 'P2: vs global DP prototypes'),
             ('count_fusion', 'P3: vs count-weighted fusion'), ('local_lr', 'vs local LR'),
             ('dppl_cosine', 'vs DPPL-style cosine')]


def bacc(y, p, classes):
    return np.mean([np.mean(p[y == k] == k) for k in classes])


def main(B=2000, root='../04_Outputs/results/v6/repro', feats='../02_Code/features/fedisic_biomedclip.npz',
         out='../04_Outputs/results/v6/analysis'):
    rows = pd.read_csv(Path(root) / 'primary_rerun.csv')
    preds = np.load(Path(root) / 'primary_rerun_preds.npz', allow_pickle=True)['preds']
    z = np.load(feats)
    rng = np.random.default_rng(20261012)
    res = []
    for c in sorted(rows.center.unique()):
        te = np.where((z['center'] == c) & z['official_test'])[0]
        y = z['y'][te]
        classes = np.unique(y)
        idx = [rng.integers(0, len(y), len(y)) for _ in range(B)]
        def stack(method):
            sel = rows.index[(rows.center == c) & (rows.method == method)]
            return np.vstack([preds[i] for i in sel])  # reps x n
        P = stack('privfuse_oc')
        for comp, lab in CONTRASTS:
            Q = stack(comp)
            point = np.mean([bacc(y, P[r], classes) - bacc(y, Q[r], classes) for r in range(len(P))])
            boots = []
            for ii in idx:
                yb = y[ii]
                cl = np.unique(yb)
                boots.append(np.mean([bacc(yb, P[r][ii], cl) - bacc(yb, Q[r][ii], cl) for r in range(len(P))]))
            lo, hi = np.percentile(boots, [2.5, 97.5])
            res.append(dict(center=int(c), contrast=lab, diff=point, lo=lo, hi=hi, n_test=len(y)))
    df = pd.DataFrame(res)
    df.round(4).to_csv(Path(out) / 'table_bootstrap_ci.csv', index=False)
    lines = ['\\begin{table}[t]', '\\centering\\scriptsize',
             '\\caption{Per-center differences in balanced accuracy (PrivFuse minus comparator) at the primary setting, '
             'averaged over 20 repetitions, with 95\\% percentile bootstrap intervals from resampling official-test records '
             f'({B} draws). Intervals quantify test-sample uncertainty at each center, not between-center variation; they can be asymmetric because several centers have classes with only one or two test records.}}'
             '\\label{tab:boot}', '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{l' + 'c' * 6 + '}', '\\toprule',
             'Contrast & ' + ' & '.join(f'C{c} ($n$={n})' for c, n in df.groupby('center').n_test.first().items())
             + '\\\\', '\\midrule']
    for lab in [l for _, l in CONTRASTS]:
        s = df[df.contrast == lab].sort_values('center')
        cells = [f'{d:+.3f} [{a:+.3f}, {b:+.3f}]' for d, a, b in zip(s['diff'], s.lo, s.hi)]
        lines.append(lab + ' & ' + ' & '.join(cells) + '\\\\')
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table}']
    (Path(out) / 'table_bootstrap_ci.tex').write_text('\n'.join(lines), encoding='utf-8')
    excl = {lab: int(((df.contrast == lab) & ((df.lo > 0) | (df.hi < 0))).sum()) for _, lab in CONTRASTS}
    pos = {lab: int(((df.contrast == lab) & (df.lo > 0)).sum()) for _, lab in CONTRASTS}
    neg = {lab: int(((df.contrast == lab) & (df.hi < 0)).sum()) for _, lab in CONTRASTS}
    (Path(out) / 'bootstrap_summary.json').write_text(json.dumps({'excluding_zero': excl, 'positive': pos,
                                                                  'negative': neg}, indent=1))
    macro = []
    for key, lab in zip(['POne', 'PTwo', 'PThree', 'LR', 'DPPL'], [l for _, l in CONTRASTS]):
        macro.append(f'\\newcommand{{\\numBoot{key}Pos}}{{{pos[lab]}}}')
        macro.append(f'\\newcommand{{\\numBoot{key}Neg}}{{{neg[lab]}}}')
    (Path(out) / 'numbers_boot.tex').write_text('\n'.join(macro) + '\n', encoding='utf-8')
    print(df.round(3).to_string())
    print(pos, neg)


if __name__ == '__main__':
    main()
