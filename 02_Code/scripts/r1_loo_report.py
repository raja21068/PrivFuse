"""Addendum A analysis: global models with/without the target's packet against EB-Shrink+OC and Local LDA.
Writes results/r1/loo_paired.csv and loo_means.csv. Run from 02_Code/. Same unit, bootstrap and stratification as r1_report.py."""
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
HERE = Path(__file__).resolve()
s = importlib.util.spec_from_file_location('t', HERE.parent / 'kbs_tables_mcc.py')
T = importlib.util.module_from_spec(s); s.loader.exec_module(T)
O = Path('../04_Outputs/results/r1')
TWO = {'tc': T.two_class_sites('features/tcga_biomedclip.npz'), 'st': T.two_class_sites('features/tcga_stad_biomedclip.npz')}
CONF = ['main_eps1'] + [f'seed{x}' for x in range(20261013, 20261018)] + ['d16', 'd32', 'd128', 'clip']
G = ['dppl', 'glda', 'dpgh']


def load(conf, ds):
    stem, eps = ('main', float(conf[8:])) if conf.startswith('main_eps') else (conf, 1.0)
    fs = [O / f'{stem}_{ds}.csv', O / f'loo_{stem}_{ds}.csv']
    if not all(f.exists() for f in fs):
        return None
    d = pd.concat([pd.read_csv(f) for f in fs]); d = d[d.eps == eps]
    if ds in TWO:
        d = d[d.center.isin(TWO[ds])]
    return d.assign(ds=ds)


def ci(delta, n=5000):
    """Percentile bootstrap over institutions, stratified by dataset (vectorised form of r1_report.ci)."""
    rng = np.random.default_rng(2026)
    g = [x.values for _, x in delta.groupby(level=0)]
    b = sum(x[rng.integers(0, len(x), (n, len(x)))].sum(1) for x in g) / len(delta)
    return (delta.mean(), *np.percentile(b, [2.5, 97.5]), int((delta > 0).sum()), len(delta))


rows, means = [], []
for conf in CONF + ['main_eps4']:
    P = {k: load(conf, k) for k in ('fi', 'ca', 'tc', 'st')}
    P = {k: v for k, v in P.items() if v is not None}
    if not {'fi', 'ca', 'tc'} <= set(P):
        print('INCOMPLETE', conf); continue
    for name, d in {'dev': pd.concat([P[k] for k in ('fi', 'ca', 'tc')]), **P}.items():
        for b, g in d.groupby('budget_label'):
            i = g.groupby(['ds', 'center', 'method']).bacc.mean().unstack('method') * 100
            mc = g.groupby(['ds', 'center', 'method']).mcc.mean().unstack('method')
            for m in i:
                means.append(dict(conf=conf, ds=name, n_b=b, method=m, bacc=i[m].mean(), mcc=mc[m].mean()))
            pairs = [('eb_shrink_oc', f'{m}_{t}') for m in G for t in ('all', 'loo')] + [(f'{m}_{t}', 'local_lda') for m in G for t in ('all', 'loo')] \
                + [(f'{m}_loo', f'{m}_all') for m in G] + [('dpgh_loo', 'dppl_loo'), ('eb_shrink_oc', 'dpfedpft_loo'), ('dpfedpft_loo', 'local_lda')]
            for x, y in pairs:
                if x in i and y in i:
                    rows.append(dict(zip(('conf', 'ds', 'n_b', 'a', 'b', 'mean', 'lo', 'hi', 'pos', 'n'), (conf, name, b, x, y, *ci(i[x] - i[y])))))
P = pd.DataFrame(rows); P.to_csv(O / 'loo_paired.csv', index=False)
M = pd.DataFrame(means); M.to_csv(O / 'loo_means.csv', index=False)
if __name__ == '__main__':
    P['s'] = P.apply(lambda r: '%+.2f [%+.2f,%+.2f] %d/%d' % (r['mean'], r.lo, r.hi, r.pos, r.n), axis=1)
    P['pair'] = P.a + '-' + P.b
    for ds in ('dev', 'st'):
        for b in (16, 64):
            q = P[(P.ds == ds) & (P.n_b == b) & P.b.isin(['dppl_loo', 'dpgh_all', 'dpgh_loo', 'glda_loo']) & (P.a == 'eb_shrink_oc')]
            print('\n##', ds, b); print(q.pivot(index='conf', columns='b', values='s').to_string())
    q = P[(P.conf == 'main_eps1') & (P.b.str.endswith('_all') & P.a.str.endswith('_loo') | (P.a.isin(['eb_shrink_oc']) & P.b.str.endswith('_loo')))]
    print('\n## main per dataset'); print(q.pivot(index=['pair', 'n_b'], columns='ds', values='s').to_string())
    for c in ('main_eps1', 'main_eps4'):
        q = M[(M.conf == c) & M.method.str.contains('_all|_loo|local|oc$|dpfedpft')]
        print('\n## means', c); print(q[q.ds != 'dev'].pivot(index='method', columns=['ds', 'n_b'], values='bacc').round(1).to_string())
