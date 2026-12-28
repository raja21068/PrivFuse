"""Deviation 5 (exploratory): cluster-aware PrivFuse on patient-clustered datasets (Camelyon17, TCGA).

The local count n_k is replaced by n_eff_k = n_k / deff_k with deff_k = CR1 cluster-robust variance of the local
class mean over the site's patients divided by the Lemma-1 i.i.d. variance (deff_k >= 1; n_eff = 1 if one patient).
Splits, packets and the shared methods replicate v7_run.py exactly (checked against results/v7/test).
"""
import argparse
import importlib.util
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'src'))
spec = importlib.util.spec_from_file_location('v7run', HERE.parent / 'v7_run.py')
V7 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(V7)
from trustfed_v6.fusion import analytic_gaussian_sigma, fuse_class_spectral, release_packet, shared_shift_profile  # noqa: E402,F401

R, K = V7.R, V7.K


def effective_counts(xl, yl, ul, counts):
    neff = counts.astype(float).copy()
    deff = np.ones(K)
    for k in range(K):
        if counts[k] < 2:
            continue
        sel = yl == k
        x, u = xl[sel], ul[sel]
        pats = np.unique(u)
        m = x.mean(0)
        if len(pats) < 2:
            neff[k] = 1.0
            deff[k] = counts[k]
            continue
        v_iid = max(1 - float(m @ m), 1e-9) / (counts[k] - 1)
        n = len(x)
        v_cl = sum((np.sum(u == p) / n) ** 2 * float(((x[u == p].mean(0) - m) ** 2).sum()) for p in pats) \
            * len(pats) / (len(pats) - 1)
        deff[k] = max(1.0, v_cl / v_iid)
        neff[k] = max(1.0, counts[k] / deff[k])
    return neff, deff


def privfuse_neff(xl, yl, counts, neff, peer, V, dd, ev, U):
    """v6/v7 PrivFuse (proportional allocation, no dependence correction) with effective local counts."""
    peer_oc, ok = R.offset_corrected(peer, xl, yl, counts, V, dd)
    Nt = peer[:, dd]
    out = []
    for k in range(K):
        mloc = xl[yl == k].mean(0) if counts[k] else None
        if counts[k] >= 1 and ok[k]:
            pr, _ = fuse_class_spectral(mloc, float(neff[k]), peer_oc[k, :dd], Nt[k], V, ev, U)
        elif counts[k] >= 1:
            pr = mloc
        elif ok[k]:
            pr = peer_oc[k, :dd] / Nt[k]
        else:
            pr = None
        out.append(pr)
    return out


def run(a):
    frozen = json.loads(Path(a.frozen).read_text())
    z = np.load(a.features)
    X0, Y, CEN, TEST, UNIT = z['x'], z['y'], z['center'], z['official_test'], z['unit']
    out = Path(a.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    X = R.project(X0, 64)
    dd = X.shape[1]
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    if a.dev:   # development split: hold out 25% of each site's TRAINING patients
        for c in centers:
            pats = np.random.default_rng([int(c), 2026]).permutation(np.unique(UNIT[tr[c]]))
            nd = max(1, int(round(0.25 * len(pats))))
            dev = np.isin(UNIT[tr[c]], pats[:nd])
            te[c], tr[c] = np.sort(tr[c][dev]), np.sort(tr[c][~dev])
    eps_grid = [float(e) for e in a.eps]
    budgets = [None if b == 'all' else int(b) for b in a.budgets]
    rows, t0 = [], time.time()
    for r in range(a.reps):
        split = {}
        for c in centers:
            idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            n_aud = int(round(0.3 * len(idx)))
            split[c] = (idx[n_aud:], idx[:n_aud])
        packets = {}
        for e in eps_grid:
            sigma = 0.0 if math.isinf(e) else analytic_gaussian_sigma(e, 1e-5)
            prng = np.random.default_rng([r, int(1000 * min(e, 1e6)), 99, dd])
            packets[e] = (sigma, {c: release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers})
        for c in centers:
            pool, _ = split[c]
            xte, yte = X[te[c]], Y[te[c]]
            peers = [j for j in centers if j != c]
            if len(yte) == 0:
                continue
            for nb in budgets:
                loc = pool if nb is None or nb >= len(pool) else \
                    np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl, ul = X[loc], Y[loc], UNIT[loc]
                counts = np.bincount(yl, minlength=K)
                base = dict(center=int(c), rep=r, phase='dev' if a.dev else 'test', n_budget=len(loc),
                            budget_label='all' if nb is None else str(nb))
                res = V7.residuals(xl, yl, counts)
                covs = {cv: V7.cov_estimate(res, cv) for cv in ('lw', 'iso')}
                eigs = {cv: np.linalg.eigh(S) for cv, S in covs.items()}
                neff, deff = effective_counts(xl, yl, ul, counts)
                from sklearn.linear_model import LogisticRegression
                P_lr = np.zeros((len(xte), K))
                if len(np.unique(yl)) > 1:
                    clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(xl, yl)
                    P_lr[:, clf.classes_] = clf.predict_proba(xte)
                else:
                    P_lr[:, yl[0]] = 1
                nnum = 10 ** 6 if nb is None else nb
                cv7 = 'iso' if nnum <= frozen['n_star'] else 'lw'
                for e in eps_grid:
                    sigma, pk = packets[e]
                    V = sigma ** 2 * len(peers)
                    peer = sum(pk[j] for j in peers)
                    rows.append({**base, 'eps': e, 'method': 'local_lr', 'mean_deff': float(np.mean(deff[counts >= 2])) if (counts >= 2).any() else 1.0, **V7.metr(yte, P_lr)})
                    for cv, tag in (('lw', 'pf_lw_prop'), (cv7, 'privfuse_v7')):
                        ev, U = eigs[cv]
                        pl, _ = V7.privfuse(xl, yl, counts, peer, V, dd, ev, U, 'prop', False)
                        rows.append({**base, 'eps': e, 'method': tag, **V7.metr(yte, V7.LDA(pl, covs[cv], counts).proba(xte))})
                        pc = privfuse_neff(xl, yl, counts, neff, peer, V, dd, ev, U)
                        rows.append({**base, 'eps': e, 'method': tag + '_cluster',
                                     **V7.metr(yte, V7.LDA(pc, covs[cv], counts).proba(xte))})
        print(f'rep {r} rows={len(rows)} {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--frozen', default='../04_Outputs/results/v7/frozen_design.json')
    ap.add_argument('--eps', nargs='+', default=['0.25', '0.5', '1', '2', '4', '8', 'inf'])
    ap.add_argument('--budgets', nargs='+', default=['16', '32', '64', '128', '256', 'all'])
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--dev', action='store_true')
    run(ap.parse_args())
