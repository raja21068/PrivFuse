"""Analysis for 03_Evidence/protocol/R1_REVISION_PLAN.md. Run from 02_Code/. Writes results/r1/paired.csv, means.csv, claims.csv."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
s = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(s); s.loader.exec_module(T)
O = Path('../04_Outputs/results/r1')
TWO = {'tc': T.two_class_sites('features/tcga_biomedclip.npz'), 'st': T.two_class_sites('features/tcga_stad_biomedclip.npz')}
SEEDS = range(20261013, 20261018)
CONF = ['main_eps1'] + [f'seed{x}' for x in SEEDS] + ['d16', 'd32', 'd128', 'clip']
PAIRS = [('eb_shrink_oc', 'local_lda'), ('eb_shrink', 'local_lda'), ('privfuse_oc', 'local_lda'), ('dppl_cosine', 'local_lda'),
         ('dp_global_lda', 'local_lda'), ('privfuse_oc', 'eb_shrink_oc'), ('eb_shrink_oc', 'dppl_cosine'),
         ('privfuse_oc', 'dppl_cosine'), ('eb_maha_oc', 'eb_shrink_oc'), ('eb_maha', 'eb_shrink'),
         ('vpp_count', 'count_fusion'), ('vpp_global', 'dp_global_lda'), ('vpp_dppl', 'dppl_cosine'),
         ('vppfree_dppl', 'dppl_cosine'), ('eb_shrink_oc', 'vpp_dppl'), ('eb_shrink_oc', 'dpfedpft'),
         ('eb_shrink_oc', 'dpfedpft_local'), ('eb_shrink_oc', 'dpgh_g0.5')]


def load(conf, ds):
    stem, eps = ('main', float(conf[8:])) if conf.startswith('main_eps') else (conf, 1.0)
    f = O / f'{stem}_{ds}.csv'
    if not f.exists():
        return None
    d = pd.read_csv(f); d = d[d.eps == eps]
    if ds in TWO:
        d = d[d.center.isin(TWO[ds])]
    return d.assign(ds=ds)


def ci(delta):
    rng = np.random.default_rng(2026)
    g = [x.values for _, x in delta.groupby(level=0)]
    b = [np.concatenate([x[rng.integers(0, len(x), len(x))] for x in g]).mean() for _ in range(5000)]
    return (delta.mean(), *np.percentile(b, [2.5, 97.5]), int((delta > 0).sum()), len(delta))


rows, means = [], []
for conf in CONF + ['main_eps4']:
    parts = {k: load(conf, k) for k in ('fi', 'ca', 'tc', 'st')}
    dev = [parts[k] for k in ('fi', 'ca', 'tc') if parts[k] is not None]
    if len(dev) < 3:
        print('INCOMPLETE', conf); continue
    sets = {'dev': pd.concat(dev), **{k: v for k, v in parts.items() if v is not None}}
    for name, d in sets.items():
        for b, g in d.groupby('budget_label'):
            i = g.groupby(['ds', 'center', 'method']).bacc.mean().unstack('method') * 100
            if name != 'dev':
                mc = g.groupby(['center', 'method']).mcc.mean().groupby('method').mean()
                for m, v in i.mean().items():
                    means.append(dict(conf=conf, ds=name, n_b=b, method=m, bacc=v, mcc=mc[m]))
            for x, y in PAIRS:
                if x in i and y in i:
                    rows.append(dict(zip(('conf', 'ds', 'n_b', 'a', 'b', 'mean', 'lo', 'hi', 'pos', 'n'),
                                         (conf, name, b, x, y, *ci(i[x] - i[y])))))
P = pd.DataFrame(rows); P.to_csv(O / 'paired.csv', index=False)
pd.DataFrame(means).to_csv(O / 'means.csv', index=False)


def get(conf, ds, b, x, y):
    return P[(P.conf == conf) & (P.ds == ds) & (P.n_b == b) & (P.a == x) & (P.b == y)].iloc[0]


C = []
for conf in [c for c in CONF if c in set(P.conf)]:
    q = lambda *a: get(conf, *a)
    C.append(dict(conf=conf, C1=q('dev', 16, 'eb_shrink_oc', 'local_lda').lo > 0,
                  C2=max(q('dev', b, 'privfuse_oc', 'eb_shrink_oc').hi for b in (16, 64)) < 1,
                  C3=q('fi', 64, 'dp_global_lda', 'local_lda')['mean'] < 0 < q('ca', 64, 'dp_global_lda', 'local_lda')['mean'],
                  C4=max(q('tc', b, 'eb_shrink_oc', 'dppl_cosine')['mean'] for b in (16, 64)) <= 0,
                  C5=all(-1 < q('dev', b, 'eb_maha_oc', 'eb_shrink_oc').lo and q('dev', b, 'eb_maha_oc', 'eb_shrink_oc').hi < 1
                         for b in (16, 64))))
C = pd.DataFrame(C); C.to_csv(O / 'claims.csv', index=False)
print(C.to_string(index=False))
