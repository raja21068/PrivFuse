"""Pre-specified secondary endpoint (V11 plan): patient-level classification on the external cohort.
For each test patient, the predicted probability of MSIMUT is the mean tile probability; the patient is predicted
MSIMUT if it is >= 0.5. Methods: Local LR, Global-DP, DPPL, PrivFuse (v6), EB-Shrink, EB-Shrink+OC;
eps = 1, n_b in {16, 64}, 20 runs; same splits, packets and code path as the stored runners.
Usage: TRUSTFED_K=2 python v11_patient_level.py <features.npz> <out.csv>"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

HERE = Path(__file__).resolve()


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, HERE.parent / file)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


E = load('ext', 'v6_extended.py')
EB = load('eb', 'kbs_eb_baseline.py')
R, K = E.R, E.K


def main(path, out):
    z = np.load(path)
    X = R.project(z['x'], 64)
    Y, CEN, TEST, UNIT = z['y'], z['center'], z['official_test'], z['unit']
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    sigma = E.analytic_gaussian_sigma(1.0, 1e-5)
    rows = []
    for r in range(20):
        prng = np.random.default_rng([r, 1000, 99, 64])
        pk = {c: E.release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers}
        glob = sum(pk.values())
        for c in centers:
            idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            pool = idx[int(round(0.3 * len(idx))):]
            xte, yte, ute = X[te[c]], Y[te[c]], UNIT[te[c]]
            peers = [j for j in centers if j != c]
            V = sigma ** 2 * len(peers)
            peer = sum(pk[j] for j in peers)
            for nb in (16, 64):
                loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                counts = np.bincount(yl, minlength=K)
                evals, evecs = E.eig(xl, yl, counts)
                gl = E.global_protos(glob, sigma ** 2 * len(pk), 64)
                G = np.vstack([p / max(np.linalg.norm(p), 1e-12) if p is not None else np.full(64, np.nan) for p in gl])
                S = xte @ np.nan_to_num(G, nan=0.0).T
                S[:, np.isnan(G).any(1)] = -np.inf
                probs = {
                    'local_lr': E.lr_proba(xl, yl, xte),
                    'dp_global_lda': E.LDA(gl, xl, yl, counts).proba(xte),
                    'dppl_cosine': E.softmax_rows(S),
                    'privfuse_oc': E.LDA(E.privfuse_protos(xl, yl, counts, peer, V, 64, evals, evecs), xl, yl, counts).proba(xte),
                    'eb_shrink': E.LDA(EB.eb_protos(xl, yl, counts, peer, V, 64, evals, False), xl, yl, counts).proba(xte),
                    'eb_shrink_oc': E.LDA(EB.eb_protos(xl, yl, counts, peer, V, 64, evals, True), xl, yl, counts).proba(xte),
                }
                pats = np.unique(ute)
                ytrue = np.array([int(yte[ute == p][0]) for p in pats])
                for m, P in probs.items():
                    P = np.nan_to_num(P, nan=0.0)
                    score = np.array([P[ute == p, 1].mean() for p in pats])
                    ypred = (score >= 0.5).astype(int)
                    two = len(np.unique(ytrue)) == 2
                    rows.append(dict(center=int(c), rep=r, budget_label=str(nb), eps=1.0, method=m,
                                     n_patients=len(pats), n_pos=int(ytrue.sum()), two_class=two,
                                     bacc=balanced_accuracy_score(ytrue, ypred),
                                     mcc=float(matthews_corrcoef(ytrue, ypred)) if two else np.nan))
        print('rep', r, flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
