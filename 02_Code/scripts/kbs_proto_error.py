"""Prototype estimation error ||mu_hat_k - mu_k^test|| for Local, Global-DP and PrivFuse prototypes,
averaged over classes observed locally and present in the client's test set, over all clients and 20 runs
(eps=1, n_b in {16, 64}). Same splits, packets and code path as v6_extended.py.
Usage: TRUSTFED_K=<K> python kbs_proto_error.py <features.npz> <out.csv>"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('ext', HERE.parent / 'v6_extended.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
R, K = E.R, E.K

z = np.load(sys.argv[1])
X = R.project(z['x'], 64)
Y, CEN, TEST = z['y'], z['center'], z['official_test']
centers = sorted(np.unique(CEN))
tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
eps = 1.0
sigma = E.analytic_gaussian_sigma(eps, 1e-5)
rows = []
for r in range(20):
    prng = np.random.default_rng([r, int(1000 * eps), 99, 64])
    pk = {c: E.release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers}
    glob = sum(pk.values())
    for c in centers:
        idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
        pool = idx[int(round(0.3 * len(idx))):]
        xte, yte = X[te[c]], Y[te[c]]
        peers = [j for j in centers if j != c]
        for nb in (16, 64):
            loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
            xl, yl = X[loc], Y[loc]
            counts = np.bincount(yl, minlength=K)
            evals, evecs = E.eig(xl, yl, counts)
            P = {'local': [xl[yl == k].mean(0) if counts[k] else None for k in range(K)],
                 'global_dp': E.global_protos(glob, sigma ** 2 * len(pk), 64),
                 'privfuse': E.privfuse_protos(xl, yl, counts, sum(pk[j] for j in peers), sigma ** 2 * len(peers),
                                               64, evals, evecs)}
            for k in range(K):
                if counts[k] == 0 or not (yte == k).any():
                    continue
                mu = xte[yte == k].mean(0)
                for m, pr in P.items():
                    if pr[k] is not None:
                        rows.append(dict(rep=r, center=int(c), budget=nb, cls=k, n_local=int(counts[k]), method=m,
                                     err=float(np.linalg.norm(pr[k] - mu))))
    print('rep', r, flush=True)
pd.DataFrame(rows).to_csv(sys.argv[2], index=False)
