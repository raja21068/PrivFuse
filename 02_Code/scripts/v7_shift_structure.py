"""Plan item M: measure the common-mode share of between-site class-mean displacement (non-private, full
official-train data, projected d=64 features) and relate it to the gain of offset correction.

For target c and class k (>= 20 records on both sides): Delta_k = mean_target_k - mean_peers_k.
Noise-corrected energy  E_k = ||Delta_k||^2 - v_t - v_p  (unbiased sampling-variance correction).
Common vector a = sum_k w_k Delta_k / sum_k w_k with w_k = n_k (target counts).
common_share = (sum_k w_k ||a||^2) / (sum_k w_k E_k)   (fraction of shift energy explained by a).
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('runner', HERE.parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)


def var_mean(x):
    return max(0.0, 1.0 - float(x.mean(0) @ x.mean(0))) / max(len(x) - 1, 1)


def analyse(features, tag):
    z = np.load(features)
    X = R.project(z['x'], 64)
    Y, C, T = z['y'], z['center'], z['official_test']
    rows = []
    for c in np.unique(C):
        t = (C == c) & ~T
        p = (C != c) & ~T
        D, W, E = [], [], []
        for k in np.unique(Y):
            xt, xp = X[t & (Y == k)], X[p & (Y == k)]
            if len(xt) < 20 or len(xp) < 20:
                continue
            d = xt.mean(0) - xp.mean(0)
            D.append(d); W.append(len(xt)); E.append(float(d @ d) - var_mean(xt) - var_mean(xp))
        if len(D) < 2:
            continue
        D, W, E = np.array(D), np.array(W, float), np.array(E)
        a = (W[:, None] * D).sum(0) / W.sum()
        share = float(W.sum() * (a @ a) / max((W * E).sum(), 1e-12))
        M = np.array([X[t & (Y == k)].mean(0) for k in np.unique(Y) if (t & (Y == k)).sum() >= 20])
        sep = np.mean([float((M[i] - M[j]) @ (M[i] - M[j])) for i in range(len(M)) for j in range(i + 1, len(M))])
        resid_energy = float((W * np.maximum(E - (a @ a), 0)).sum() / W.sum())
        rows.append(dict(dataset=tag, center=int(c), classes=len(D), class_separation=sep,
                         residual_shift_energy=resid_energy, residual_to_separation=resid_energy / sep,
                         shift_energy=float((W * E).sum() / W.sum()),
                         common_norm2=float(a @ a), common_share=min(share, 1.0)))
    return pd.DataFrame(rows)


def main():
    out = Path('../04_Outputs/results/v7/analysis'); out.mkdir(parents=True, exist_ok=True)
    df = pd.concat([analyse('../02_Code/features/fedisic_biomedclip.npz', 'Fed-ISIC2019'),
                    analyse('../02_Code/features/camelyon_biomedclip.npz', 'Camelyon17')])
    # offset-correction gain from the v6 runs (privfuse_oc - shrink_spec), eps = 1 and inf, n_b = 64
    gains = []
    for tag, f in (('Fed-ISIC2019', '../04_Outputs/results/v6/final/biomedclip_d64.csv'),
                   ('Camelyon17', '../04_Outputs/results/v6/camelyon/record.csv')):
        d = pd.read_csv(f); d['budget_label'] = d.budget_label.astype(str)
        for e in (1.0, float('inf')):
            s = d[(d.eps == e) & (d.budget_label == '64') & d.method.isin(['privfuse_oc', 'shrink_spec'])]
            g = s.groupby(['center', 'method']).bacc.mean().unstack()
            gains.append(pd.DataFrame({'dataset': tag, 'center': g.index, f'oc_gain_eps{e:g}': (g.privfuse_oc - g.shrink_spec).values}))
    G = pd.concat(gains).groupby(['dataset', 'center']).first().reset_index()
    df = df.merge(G, on=['dataset', 'center'], how='left')
    df.round(5).to_csv(out / 'shift_structure.csv', index=False)
    from scipy.stats import spearmanr
    summ = {}
    for col in ('oc_gain_eps1', 'oc_gain_epsinf'):
        r, p = spearmanr(df.common_norm2, df[col])
        summ[col] = dict(spearman_common_norm2=float(r), p=float(p), n=int(len(df)))
    summ['median_common_share'] = df.groupby('dataset').common_share.median().round(3).to_dict()
    summ['median_common_share_ge5_classes'] = float(df[df.classes >= 5].common_share.median())
    summ['median_residual_to_separation'] = df.groupby('dataset').residual_to_separation.median().round(3).to_dict()
    summ['median_shift_to_separation'] = (df.shift_energy / df.class_separation).groupby(df.dataset).median().round(3).to_dict()
    (out / 'shift_structure_summary.json').write_text(json.dumps(summ, indent=1))
    BS = chr(92)
    mac = {'ShiftCommonISICFive': df[(df.dataset == 'Fed-ISIC2019') & (df.classes >= 5)].common_share.median(),
           'ShiftCommonISICMin': df[(df.dataset == 'Fed-ISIC2019') & (df.classes >= 5)].common_share.min(),
           'ShiftCommonISICMax': df[(df.dataset == 'Fed-ISIC2019') & (df.classes >= 5)].common_share.max(),
           'ShiftRatioISIC': summ['median_shift_to_separation']['Fed-ISIC2019'],
           'ShiftRatioCam': summ['median_shift_to_separation']['Camelyon17'],
           'ResidRatioISIC': summ['median_residual_to_separation']['Fed-ISIC2019'],
           'ResidRatioCam': summ['median_residual_to_separation']['Camelyon17'],
           'ShiftOCRho': summ['oc_gain_eps1']['spearman_common_norm2'],
           'ShiftOCP': summ['oc_gain_eps1']['p']}
    (out / 'numbers_shift.tex').write_text('\n'.join(
        f'{BS}newcommand{{{BS}num{k}}}{{{v:.2f}}}' for k, v in mac.items()) + '\n', encoding='utf-8')
    print(df.round(4).to_string()); print(json.dumps(summ, indent=1))


if __name__ == '__main__':
    main()
