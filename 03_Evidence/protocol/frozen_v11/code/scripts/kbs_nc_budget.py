"""Exploratory (journal revision): when does privacy-noise calibration matter?
Three arms of PrivFuse on identical splits and packets as the stored runs (v6 seeds):
  full      : noise variance in the usability check and in the direction-wise weights (primary method)
  no_nc     : usability check kept, noise variance removed from the weights (ablation 'NC')
  agnostic  : no usability check (any positive noisy count) and no noise variance in the weights
For eps in {0.25,0.5,1,2,4,8}, n_b in {16,64}, 20 runs. Per client and run: BACC, mean prototype squared error
against the client's test class means (classes observed locally and present in test), share of
locally observed classes whose peer class passes the 3 sqrt(V) check, and negative transfer (BACC below Local LR).
Usage: TRUSTFED_K=<K> python kbs_nc_budget.py <features.npz> <out.csv>"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('ext', HERE.parent / 'v6_extended.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
R, K = E.R, E.K
EPS = [0.25, 0.5, 1.0, 2.0, 4.0, 8.0]
TINY = 1e-9  # 'agnostic' arm: accept any positive noisy count


def protos(xl, yl, counts, peer, V, dd, evals, evecs, dp_aware, min_snr):
    peer_oc, _ = R.offset_corrected(peer, xl, yl, counts, V, dd, min_snr=min_snr)
    sep2 = R.local_sep2(xl, yl, counts)
    out = []
    for k in range(K):
        if counts[k] >= 1:
            pr, _ = E.fuse_class_spectral(xl[yl == k].mean(0), int(counts[k]), peer_oc[k, :dd], peer_oc[k, dd], V,
                                          evals, evecs, min_snr=min_snr, dp_aware=dp_aware)
        else:
            pr = E.absent_class_prototype(peer_oc[k, :dd], peer_oc[k, dd], V, sep2, rule='raw', min_snr=min_snr)
        out.append(pr)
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
                evals, evecs = E.eig(xl, yl, counts)
                b_lr = balanced_accuracy_score(yte, E.lr_proba(xl, yl, xte).argmax(1))
                cls = [k for k in range(K) if counts[k] >= 1 and (yte == k).any()]
                truth = {k: xte[yte == k].mean(0) for k in cls}
                for e in EPS:
                    sigma, pk = packets[e]
                    V = sigma ** 2 * len(peers)
                    peer = sum(pk[j] for j in peers)
                    usable = np.mean([peer[k, 64] > 3 * math.sqrt(V) for k in range(K) if counts[k] >= 1])
                    for arm, aware, snr in (('full', True, 3.0), ('no_nc', False, 3.0), ('agnostic', False, TINY)):
                        P = protos(xl, yl, counts, peer, V, 64, evals, evecs, aware, snr)
                        pred = E.LDA(P, xl, yl, counts).proba(xte).argmax(1)
                        b = balanced_accuracy_score(yte, pred)
                        err = np.mean([np.sum((P[k] - truth[k]) ** 2) for k in cls if P[k] is not None]) if cls else np.nan
                        rows.append(dict(rep=r, center=int(c), budget=nb, eps=e, arm=arm, bacc=b, bacc_lr=b_lr,
                                         proto_sqerr=err, usable_share=usable, neg=float(b < b_lr)))
        print('rep', r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
