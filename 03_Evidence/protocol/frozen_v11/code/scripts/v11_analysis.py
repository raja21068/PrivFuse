"""Pre-specified analysis of the external validation cohort (protocol/V11_EXTERNAL_VALIDATION_PLAN.md).
Frozen before any TCGA-STAD tile was read. Do not edit after freezing; deviations go to the plan's deviation log.

Inputs (results/v11/): v6.csv, ext.csv, v7.csv, eb.csv, nc.csv, patient.csv; features file for site composition.
Unit of inference: the institution. Delta_c = mean over 20 runs of the per-institution BACC difference.
95% intervals: bootstrap over institutions (10,000 draws); p values: exact two-sided sign-flip test over institutions
(Monte Carlo with 100,000 flips if more than 20 institutions).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(os.environ.get('V11_DIR', '../results/v11'))
OUT = R / 'analysis'
KEY = ['center', 'rep', 'eps', 'budget_label']
MARGIN = 1.0          # non-inferiority margin (percentage points), H3
MIN_TWO_CLASS = 5     # fallback rule for the primary endpoint
SHARE = ['dppl_cosine', 'count_fusion', 'dp_global_lda', 'scalar_eb', 'peer_sim', 'eb_shrink', 'eb_shrink_oc',
         'dpfedavg_ft', 'privfuse_oc']
ALL = ['local_lr', 'local_lda'] + SHARE


def read(fn, keep):
    d = pd.read_csv(R / fn)
    d['budget_label'] = d.budget_label.astype(str)
    return d[(d.eps == 1.0) & d.budget_label.isin(['16', '64']) & d.method.isin(keep)]


def two_class_sites(features):
    z = np.load(features)
    C, T, Y = z['center'], z['official_test'], z['y']
    return [int(c) for c in np.unique(C) if len(np.unique(Y[(C == c) & T])) == 2]


def inst_delta(d, a, b, budget, metric='bacc'):
    s = d[d.budget_label == budget]
    w = s.groupby(['center', 'method'])[metric].mean().unstack('method') * (100 if metric == 'bacc' else 1)
    return (w[a] - w[b]).dropna()


def boot_ci(x, rng, n=10000):
    x = np.asarray(x)
    m = np.array([x[rng.integers(0, len(x), len(x))].mean() for _ in range(n)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def signflip_p(x, rng):
    x = np.asarray(x); obs = abs(x.mean()); n = len(x)
    if n <= 20:
        signs = np.array(np.meshgrid(*[[-1, 1]] * n)).reshape(n, -1).T
    else:
        signs = rng.choice([-1, 1], size=(100000, n))
    return float(np.mean(np.abs((signs * x).mean(1)) >= obs - 1e-12))


def holm(ps):
    order = np.argsort(ps); adj = np.empty(len(ps)); run = 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i]); adj[i] = min(1.0, run)
    return adj.tolist()


def main(features):
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(20261014)
    base6 = ['local_lr', 'local_lda', 'dppl_cosine', 'count_fusion', 'dp_global_lda', 'privfuse_oc']
    d = pd.concat([read('v6.csv', base6), read('v7.csv', ['scalar_eb', 'peer_sim']), read('ext.csv', ['dpfedavg_ft']),
                   read('eb.csv', ['eb_shrink', 'eb_shrink_oc'])])
    two = two_class_sites(features)
    n_sites = int(d.center.nunique())
    primary_sites = two if len(two) >= MIN_TWO_CLASS else sorted(d.center.unique().tolist())
    endpoint = 'two-class sites' if len(two) >= MIN_TWO_CLASS else 'all sites (fallback: < 5 two-class sites)'
    dp = d[d.center.isin(primary_sites)]
    res = {'n_sites': n_sites, 'n_two_class_sites': len(two), 'primary_endpoint': endpoint, 'hypotheses': {}}
    # confirmatory hypotheses
    tests = [('H1', 'privfuse_oc', 'local_lr', '16'), ('H2', 'privfuse_oc', 'local_lr', '64')]
    ps = []
    for h, a, b, bud in tests:
        x = inst_delta(dp, a, b, bud)
        lo, hi = boot_ci(x, rng); p = signflip_p(x, rng); ps.append(p)
        res['hypotheses'][h] = dict(contrast=f'{a} - {b}', n_b=bud, mean=float(x.mean()), ci=[lo, hi], p=p,
                                    n_inst=len(x), n_pos=int((x > 0).sum()))
    for h, adj in zip(['H1', 'H2'], holm(ps)):
        res['hypotheses'][h]['p_holm'] = adj
        res['hypotheses'][h]['supported'] = bool(adj < 0.05 and res['hypotheses'][h]['mean'] > 0)
    for bud in ('16', '64'):
        x = inst_delta(dp, 'eb_shrink_oc', 'privfuse_oc', bud)
        lo, hi = boot_ci(x, rng)
        res['hypotheses'][f'H3_{bud}'] = dict(contrast='eb_shrink_oc - privfuse_oc (non-inferiority, margin 1 pp)',
                                              mean=float(x.mean()), ci=[lo, hi], noninferior=bool(lo > -MARGIN))
        x = inst_delta(dp, 'eb_shrink_oc', 'eb_shrink', bud)
        lo, hi = boot_ci(x, rng)
        res['hypotheses'][f'H4_{bud}'] = dict(contrast='eb_shrink_oc - eb_shrink (offset correction)', mean=float(x.mean()),
                                              ci=[lo, hi], p=signflip_p(x, rng))
    # secondary: method table (primary endpoint BACC, MCC), all-site BACC, negative transfer, ranks
    table = {}
    for bud in ('16', '64'):
        for scope, sub in (('primary', dp), ('all_sites', d)):
            s = sub[sub.budget_label == bud]
            run = s.groupby(['method', 'rep', 'center']).bacc.mean().groupby(['method', 'rep']).mean() * 100
            table[f'{scope}_{bud}_bacc'] = run.groupby('method').mean().round(2).to_dict()
            table[f'{scope}_{bud}_bacc_sd'] = run.groupby('method').std().round(2).to_dict()
        s = dp[dp.budget_label == bud]
        mcc = s.groupby(['method', 'rep', 'center']).mcc.mean().groupby(['method', 'rep']).mean()
        table[f'primary_{bud}_mcc'] = mcc.groupby('method').mean().round(3).to_dict()
        nt = {}
        for m in SHARE:
            x = inst_delta(dp, m, 'local_lr', bud)
            boots = [(x.values[rng.integers(0, len(x), len(x))] < 0).mean() * 100 for _ in range(5000)]
            nt[m] = dict(harmed=float((x < 0).mean() * 100), ci=[float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
                         worst=float(x.min()), mean=float(x.mean()))
        table[f'negtransfer_{bud}'] = nt
    res['table'] = table
    # secondary: noise calibration by budget
    if (R / 'nc.csv').exists():
        nc = pd.read_csv(R / 'nc.csv'); nc = nc[nc.center.isin(primary_sites)]
        w = nc.pivot_table(index=['budget', 'eps', 'rep', 'center'], columns='arm', values='bacc')
        diff = ((w['full'] - w['no_nc']) * 100).groupby(['budget', 'eps', 'rep']).mean()
        g = diff.groupby(['budget', 'eps'])
        res['nc_effect'] = {f'{b}_{e}': [float(m), float(se)] for (b, e), m, se in
                            zip(g.mean().index, g.mean().values, (g.std() / np.sqrt(g.count())).values)}
    # secondary: patient level
    if (R / 'patient.csv').exists():
        pl = pd.read_csv(R / 'patient.csv'); pl['budget_label'] = pl.budget_label.astype(str)
        pl = pl[pl.two_class]
        out = {}
        for bud in ('16', '64'):
            s = pl[pl.budget_label == bud]
            run = s.groupby(['method', 'rep']).bacc.mean() * 100
            out[bud] = {'bacc': run.groupby('method').mean().round(2).to_dict(),
                        'n_sites': int(s.center.nunique()), 'n_patients_per_site_median': float(s.groupby('center').n_patients.first().median())}
            x = s.groupby(['center', 'method']).bacc.mean().unstack()
            if {'privfuse_oc', 'local_lr'} <= set(x.columns):
                dd = (x['privfuse_oc'] - x['local_lr']) * 100
                out[bud]['pf_minus_lr'] = dict(mean=float(dd.mean()), ci=list(boot_ci(dd, rng)), p=signflip_p(dd, rng))
        res['patient_level'] = out
    (OUT / 'v11_results.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res['hypotheses'], indent=1))


if __name__ == '__main__':
    main(sys.argv[1])
