"""Matched hierarchical (empirical-Bayes) shrinkage baselines (journal revision, exploratory).
Same frozen features, splits, DP packets, LDA classifier and covariance estimate as PrivFuse (v6 seeds).
Model: the class shift b_k is random with E||b_k||^2 = tau^2, common to all classes of a site. tau^2 is estimated by
method of moments, pooling the gaps of all locally observed, usable classes:
    tau2 = max(0, mean_k [ g_k - v_L,k - v_P,k - v_DP,k ]),
    v_L,k = tr(S)/n_k, v_P,k = tr(S)/N~_k, v_DP,k = V d / N~_k^2  (S: Ledoit-Wolf within-class covariance),
and each class gets the scalar weight w_k = v_L,k / (v_L,k + v_P,k + v_DP,k + tau2) (clipped to [0,1]).
Because tau2 pools gaps across classes, the noise variance does NOT cancel in w_k (Proposition 2 does not apply).
Methods: 'eb_shrink' (uncorrected peer means), 'eb_shrink_oc' (offset-corrected peer means, as in PrivFuse).
Unobserved classes receive the (corrected) peer mean, as in PrivFuse.
Usage: TRUSTFED_K=<K> python kbs_eb_baseline.py <features.npz> <out.csv>"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('ext', HERE.parent / 'v6_extended.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
R, K = E.R, E.K
EPS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]


def eb_protos(xl, yl, counts, peer, V, dd, evals, oc):
    trS = float(np.maximum(evals, 1e-12).sum())
    if oc:
        peer, ok = R.offset_corrected(peer, xl, yl, counts, V, dd)
    else:
        ok = np.array([peer[k, dd] > 3 * math.sqrt(V) for k in range(K)])
    p = {k: peer[k, :dd] / peer[k, dd] for k in range(K) if ok[k]}
    comp, gaps = {}, []
    for k in range(K):
        if counts[k] >= 1 and ok[k]:
            m = xl[yl == k].mean(0)
            vl, vp, vdp = trS / counts[k], trS / peer[k, dd], V * dd / peer[k, dd] ** 2
            comp[k] = (m, vl, vp, vdp)
            gaps.append(float(np.sum((m - p[k]) ** 2)) - vl - vp - vdp)
    tau2 = max(0.0, float(np.mean(gaps))) if gaps else 0.0
    out = []
    for k in range(K):
        if k in comp:
            m, vl, vp, vdp = comp[k]
            w = min(1.0, max(0.0, vl / (vl + vp + vdp + tau2)))
            out.append(m + w * (p[k] - m))
        elif counts[k] >= 1:
            out.append(xl[yl == k].mean(0))
        elif ok[k]:
            out.append(p[k])
        else:
            out.append(None)
    return out


def main(path, out):
    z = np.load(path)
    X = R.project(z['x'], 64)
    Y, CEN, TEST = z['y'], z['center'], z['official_test']
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    rows = []
    for r in range(20):
        packets = {}
        for e in EPS:
            sigma = E.analytic_gaussian_sigma(e, 1e-5)
            prng = np.random.default_rng([r, int(1000 * min(e, 1e6)), 99, 64])
            packets[e] = (sigma, {c: E.release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers})
        for c in centers:
            idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            pool = idx[int(round(0.3 * len(idx))):]
            xte, yte = X[te[c]], Y[te[c]]
            peers = [j for j in centers if j != c]
            for nb in (16, 64):
                loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                counts = np.bincount(yl, minlength=K)
                evals, _ = E.eig(xl, yl, counts)
                for e in EPS:
                    sigma, pk = packets[e]
                    V = sigma ** 2 * len(peers)
                    peer = sum(pk[j] for j in peers)
                    for name, oc in (('eb_shrink', False), ('eb_shrink_oc', True)):
                        P = eb_protos(xl, yl, counts, peer, V, 64, evals, oc)
                        m = E.full_metrics(yte, E.LDA(P, xl, yl, counts).proba(xte))
                        rows.append(dict(center=int(c), rep=r, eps=e, budget_label=str(nb), method=name,
                                         bacc=m['bacc'], mcc=m['mcc']))
        print('rep', r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
