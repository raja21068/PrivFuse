"""v7 design selection on the Fed-ISIC DEV split only (plan items C, S2, D). Writes results/v7/frozen_design.json.

1. Adaptive covariance: iso if n_b <= n_star else LW, n_star in {16,32,64,128} (also 'never'/'always' iso).
2. Shift allocation in {prop, shared} and dependence correction in {False, True}.
   Criterion: center-mean dev balanced accuracy averaged over all budgets and finite eps.
3. Sharing decision: logistic regression of Y = 1[privfuse_v7 > local_lr] (cell = center x n_b x eps, mean over
   reps) on [logit(post_score), log n_b]; also a pre-release-only model on [logit(pre_score), log n_b].
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

ORDER = ['16', '32', '64', '128', '256', 'all']
NUM = {'16': 16, '32': 32, '64': 64, '128': 128, '256': 256, 'all': 10 ** 6}


def compose(d, n_star, alloc, dc):
    suf = f'_{alloc}' + ('_dc' if dc else '')
    sel = []
    for b in ORDER:
        cov = 'iso' if NUM[b] <= n_star else 'lw'
        sel.append(d[(d.budget_label == b) & (d.method == f'pf_{cov}{suf}')])
    out = pd.concat(sel).copy()
    out['method'] = 'privfuse_v7'
    return out


def cell_table(d, comp='local_lr'):
    pf = d[d.method == 'privfuse_v7'].groupby(['center', 'budget_label', 'eps']).agg(
        pf=('bacc', 'mean'), post=('post_score', 'mean'), pre=('pre_score', 'mean'))
    lo = d[d.method == comp].groupby(['center', 'budget_label', 'eps']).bacc.mean().rename('local')
    t = pf.join(lo).reset_index()
    t['y'] = (t.pf > t.local).astype(int)
    t['logn'] = np.log(t.budget_label.map(NUM).clip(upper=4000).astype(float))
    lg = lambda v: np.log(np.clip(v, 1e-4, 1 - 1e-4) / (1 - np.clip(v, 1e-4, 1 - 1e-4)))
    t['lpost'], t['lpre'] = lg(t.post), lg(t.pre)
    return t


def main():
    d = pd.read_csv('../04_Outputs/results/v7/dev/fedisic_dev.csv')
    d['budget_label'] = d.budget_label.astype(str)
    fin = d[np.isfinite(d.eps)]
    scores = []
    for n_star in (0, 16, 32, 64, 128, 10 ** 7):
        for alloc in ('prop', 'shared'):
            for dc in (False, True):
                c = compose(fin, n_star, alloc, dc)
                s = c.groupby(['budget_label', 'eps', 'center']).bacc.mean().groupby(['budget_label', 'eps']).mean().mean()
                scores.append(dict(n_star=n_star, alloc=alloc, dc=dc, dev_bacc=float(s)))
    S = pd.DataFrame(scores).sort_values('dev_bacc', ascending=False)
    best = S.iloc[0].to_dict()
    full = pd.concat([d, compose(d, best['n_star'], best['alloc'], bool(best['dc']))])
    t = cell_table(full)
    m_post = LogisticRegression(C=1.0).fit(t[['lpost', 'logn']], t.y)
    m_pre = LogisticRegression(C=1.0).fit(t[['lpre', 'logn']], t.y)
    frozen = dict(n_star=int(best['n_star']), alloc=best['alloc'], dc=bool(best['dc']),
                  dev_ranking=S.round(4).to_dict('records'),
                  decision_post=dict(coef=m_post.coef_[0].tolist(), intercept=float(m_post.intercept_[0]),
                                     features=['logit(post_score)', 'log n_b']),
                  decision_pre=dict(coef=m_pre.coef_[0].tolist(), intercept=float(m_pre.intercept_[0]),
                                    features=['logit(pre_score)', 'log n_b']),
                  dev_base_rate=float(t.y.mean()), n_dev_cells=int(len(t)),
                  frozen_at='13 Oct 2026, before any v7 test run')
    Path('../04_Outputs/results/v7/frozen_design.json').write_text(json.dumps(frozen, indent=1))
    print(S.head(12).to_string()); print(json.dumps({k: v for k, v in frozen.items() if k != 'dev_ranking'}, indent=1))


if __name__ == '__main__':
    main()
