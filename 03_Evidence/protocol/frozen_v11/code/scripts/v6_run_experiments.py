"""v6 experiment runner on cached Fed-ISIC2019 embeddings.

Implements protocol/V6_PREREGISTERED_ANALYSIS_PLAN.md. Writes one row per
(encoder, d, center, rep, epsilon, n_budget, method) to a CSV plus a per-class
prototype diagnostics CSV. Refuses to overwrite outputs.
"""
import argparse
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trustfed_v6.fusion import (PrototypeLDA, analytic_gaussian_sigma, class_log_prior,  # noqa: E402
                                fuse_class, fuse_class_spectral, absent_class_prototype, local_mean_variance, release_packet)
from trustfed_v5 import method as v5  # noqa: E402

import os
K = int(os.environ.get('TRUSTFED_K', 8))
warnings.filterwarnings('ignore')


def project(x, d, seed=20261012):
    if d is None or d >= x.shape[1]:
        return x
    P = np.random.default_rng(seed).normal(size=(x.shape[1], d)) / math.sqrt(d)
    z = x @ P
    return z / np.linalg.norm(z, axis=1, keepdims=True)


SAVE = None


def metrics(y, pred):
    if SAVE is not None:
        SAVE.append(np.asarray(pred).astype(np.int8))
    labels = np.unique(y)
    return dict(bacc=balanced_accuracy_score(y, pred),
                macro_f1=f1_score(y, pred, labels=labels, average='macro', zero_division=0),
                acc=float(np.mean(y == pred)), mcc=float(matthews_corrcoef(y, pred)))


def lr_fit_predict(xtr, ytr, xte, C=1.0):
    if len(np.unique(ytr)) < 2:
        return np.full(len(xte), ytr[0])
    clf = LogisticRegression(C=C, class_weight='balanced', max_iter=3000)
    clf.fit(xtr, ytr)
    return clf.predict(xte)


def lr_fit_proba(xtr, ytr, xte, C=1.0):
    P = np.zeros((len(xte), K))
    labs = np.unique(ytr)
    if len(labs) < 2:
        P[:, labs[0]] = 1.0
        return P
    clf = LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit(xtr, ytr)
    P[:, clf.classes_] = clf.predict_proba(xte)
    return P


def lda_proba(clf, x):
    S = clf.scores(x)
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


def lda_predict(protos, xl, yl, xte):
    counts = np.bincount(yl, minlength=K)
    means = {k: xl[yl == k].mean(0) for k in range(K) if counts[k] > 0}
    clf = PrototypeLDA(protos, xl, yl, means, class_log_prior(counts))
    return clf.predict(xte), clf


def paired_gate(y_aud, pred_local, pred_cand, alpha=0.05):
    return v5.paired_accept(y_aud, pred_local, pred_cand, alpha=alpha, comparisons=1)['accepted']


def run(a):
    data = np.load(a.features, allow_pickle=False)
    meta = json.loads(str(data['meta']))
    X0, Y, CEN, TEST = data['x'], data['y'], data['center'], data['official_test']
    global UNIT
    UNIT = data['unit'] if 'unit' in data.files else np.arange(len(Y))
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    rows, diag_rows = [], []
    preds_store = {}
    centers = sorted(np.unique(CEN))
    eps_grid = [float(e) for e in a.eps]
    budgets = [None if b == 'all' else int(b) for b in a.budgets]
    t0 = time.time()
    for d in a.dims:
        d = None if d == 0 else d
        X = project(X0, d)
        dd = X.shape[1]
        tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
        te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
        if a.dev:
            # development mode: official test is never touched; 25 % of each center's
            # official train (fixed public seed) becomes the development evaluation set
            for c in centers:
                idx = np.random.default_rng([int(c), 2026]).permutation(tr[c])
                n_dev = int(round(0.25 * len(idx)))
                te[c], tr[c] = np.sort(idx[:n_dev]), np.sort(idx[n_dev:])
        for r in range(a.reps):
            # per-center split into audit / local pool (depends on r, c only)
            split = {}
            for c in centers:
                idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
                n_aud = int(round(0.3 * len(idx)))
                split[c] = (idx[n_aud:], idx[:n_aud])
            # one packet per site per epsilon, reused by all targets and methods
            packets = {}
            for e in eps_grid:
                sigma = 0.0 if math.isinf(e) else analytic_gaussian_sigma(e, a.delta)
                prng = np.random.default_rng([r, int(1000 * min(e, 1e6)), 99, dd])
                if a.unit == 'patient':
                    sigma = 0.0 if math.isinf(e) else analytic_gaussian_sigma(e, a.delta, sensitivity=a.clip)
                    packets[e] = (sigma, {c: unit_packet(X[tr[c]], Y[tr[c]], UNIT[tr[c]], a.clip, sigma, prng)
                                          for c in centers})
                else:
                    packets[e] = (sigma, {c: release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers})
            for c in centers:
                pool, aud = split[c]
                xte, yte = X[te[c]], Y[te[c]]
                xa, ya = X[aud], Y[aud]
                peers_idx = np.concatenate([tr[j] for j in centers if j != c])
                for nb in budgets:
                    loc = pool if nb is None or nb >= len(pool) else \
                        np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                    xl, yl = X[loc], Y[loc]
                    counts = np.bincount(yl, minlength=K)
                    evals, evecs = within_class_eig(xl, yl, counts)
                    base = dict(encoder=meta['encoder'], phase='dev' if a.dev else 'test', d=dd, center=int(c), rep=r,
                                n_budget=len(loc), budget_label='all' if nb is None else nb)
                    # epsilon-independent methods
                    p_local_lda, clf_local = lda_predict(
                        [xl[yl == k].mean(0) if counts[k] else None for k in range(K)], xl, yl, xte)
                    pa_local_lda = clf_local.predict(xa)
                    indep = {'local_lda': p_local_lda,
                             'local_lr': lr_fit_predict(xl, yl, xte)}
                    if a.native_lr and d is not None:
                        indep['local_lr_native'] = lr_fit_predict(X0[loc], yl, X0[te[c]])
                    if a.pooled_lr:
                        xp = np.vstack([X[peers_idx], xl]); yp = np.concatenate([Y[peers_idx], yl])
                        indep['pooled_lr_nonprivate'] = lr_fit_predict(xp, yp, xte)
                    for e in eps_grid:
                        for m, p in indep.items():
                            rows.append({**base, 'eps': e, 'method': m, **metrics(yte, p), 'accepted': np.nan})
                    # v5 local softmax head (for RiskCoupled baseline)
                    w0 = v5.fit_local(xl, yl, K) if a.v5 else None
                    if a.ensemble:
                        P_lr = lr_fit_proba(xl, yl, xte)
                        P_lda_local = lda_proba(clf_local, xte)
                        ens_local = (0.5 * (P_lr + P_lda_local)).argmax(1)
                        for e in eps_grid:
                            rows.append({**base, 'eps': e, 'method': 'ens_local_lr_lda', **metrics(yte, ens_local),
                                         'accepted': np.nan})
                    for e in eps_grid:
                        sigma, pk = packets[e]
                        V_peer = sigma ** 2 * (len(centers) - 1)
                        peer = sum(pk[j] for j in centers if j != c)
                        glob = sum(pk[j] for j in centers)
                        V_glob = sigma ** 2 * len(centers)
                        protos = {'shrink_dp': [], 'shrink_nodp': [], 'count_fusion': [],
                                  'dp_global_lda': [], 'peer_only_lda': [],
                                  'shrink_spec': [], 'shrink_spec_iso': [], 'shrink_spec_nodp': [],
                                  'privfuse': [], 'privfuse_raw': [], 'privfuse_drop': [],
                                  'privfuse_oc': [], 'privfuse_oc_nodp': [], 'global_oc_lda': []}
                        peer_oc, okv = offset_corrected(peer, xl, yl, counts, V_peer, dd)
                        sep2 = local_sep2(xl, yl, counts)
                        for k in range(K):
                            mloc = xl[yl == k].mean(0) if counts[k] else None
                            for name, aware in (('shrink_dp', True), ('shrink_nodp', False)):
                                pr, dg = fuse_class(mloc, int(counts[k]), peer[k, :dd], peer[k, dd], V_peer,
                                                    dp_aware=aware)
                                protos[name].append(pr)
                                if name == 'shrink_dp':
                                    diag_rows.append({**base, 'eps': e, 'cls': k, 'n_local': int(counts[k]),
                                                      'n_peer_tilde': float(peer[k, dd]),
                                                      **{f: getattr(dg, f) for f in
                                                         ('weight', 'v_local', 'v_dp', 'v_peer', 'shift2',
                                                          'forecast_gain', 'usable')},
                                                      **realized_errors(mloc, pr, X[te[c]][yte == k],
                                                                        counts[k])})
                            for name, sm, aware in (('shrink_spec', 'prop', True), ('shrink_spec_iso', 'iso', True),
                                                    ('shrink_spec_nodp', 'prop', False)):
                                pr, _ = fuse_class_spectral(mloc, int(counts[k]), peer[k, :dd], peer[k, dd], V_peer,
                                                            evals, evecs, shift_model=sm, dp_aware=aware)
                                protos[name].append(pr)
                            for name, rule in (('privfuse', 'gate'), ('privfuse_raw', 'raw'), ('privfuse_drop', 'drop')):
                                if counts[k] >= 1:
                                    pr, _ = fuse_class_spectral(mloc, int(counts[k]), peer[k, :dd], peer[k, dd],
                                                                V_peer, evals, evecs)
                                else:
                                    pr = absent_class_prototype(peer[k, :dd], peer[k, dd], V_peer, sep2, rule=rule)
                                protos[name].append(pr)
                            # common-mode (acquisition) offset removed before fusion; nothing new released
                            if counts[k] >= 1:
                                pr, _ = fuse_class_spectral(mloc, int(counts[k]), peer_oc[k, :dd], peer_oc[k, dd],
                                                            V_peer, evals, evecs)
                            else:
                                pr = absent_class_prototype(peer_oc[k, :dd], peer_oc[k, dd], V_peer, sep2, rule='raw')
                            protos['privfuse_oc'].append(pr)
                            if counts[k] >= 1:
                                pr, _ = fuse_class_spectral(mloc, int(counts[k]), peer_oc[k, :dd], peer_oc[k, dd],
                                                            V_peer, evals, evecs, dp_aware=False)
                            protos['privfuse_oc_nodp'].append(pr)
                            protos['global_oc_lda'].append(peer_oc[k, :dd] / peer_oc[k, dd] if okv[k] else None)
                            # count weighting (FedProto-style), DP- and shift-unaware
                            nt = peer[k, dd]
                            ok = V_peer == 0 or nt > 3 * math.sqrt(V_peer)
                            if ok and counts[k]:
                                protos['count_fusion'].append(
                                    (counts[k] * mloc + peer[k, :dd]) / (counts[k] + nt))
                            elif ok:
                                protos['count_fusion'].append(peer[k, :dd] / nt)
                            else:
                                protos['count_fusion'].append(mloc)
                            ng = glob[k, dd]
                            okg = V_glob == 0 or ng > 3 * math.sqrt(V_glob)
                            protos['dp_global_lda'].append(glob[k, :dd] / ng if okg else None)
                            protos['peer_only_lda'].append(peer[k, :dd] / nt if ok else None)
                        for name, pl in protos.items():
                            if all(p is None for p in pl):
                                pred = p_local_lda; pa = pa_local_lda
                            else:
                                pred, clf = lda_predict(pl, xl, yl, xte)
                                pa = clf.predict(xa)
                            rows.append({**base, 'eps': e, 'method': name, **metrics(yte, pred), 'accepted': np.nan})
                            if a.ensemble and name == 'privfuse_oc':
                                Pf = lda_proba(clf, xte) if not all(p is None for p in pl) else P_lda_local
                                rows.append({**base, 'eps': e, 'method': 'ens_privfuse_lr',
                                             **metrics(yte, (0.5 * (P_lr + Pf)).argmax(1)), 'accepted': np.nan})
                            if name in ('privfuse_oc', 'dp_global_lda'):
                                acc = paired_gate(ya, pa_local_lda, pa)
                                rows.append({**base, 'eps': e, 'method': name + '+gate',
                                             **metrics(yte, pred if acc else p_local_lda), 'accepted': float(acc)})
                        # DPPL-style cosine nearest prototype with global DP prototypes (no local prior)
                        G = np.vstack([p / max(np.linalg.norm(p), 1e-12) if p is not None else np.full(dd, np.nan)
                                       for p in protos['dp_global_lda']])
                        S = xte @ np.nan_to_num(G, nan=0.0).T
                        S[:, np.isnan(G).any(1)] = -np.inf
                        rows.append({**base, 'eps': e, 'method': 'dppl_cosine', **metrics(yte, S.argmax(1)),
                                     'accepted': np.nan})
                        if a.v5:
                            cents = [v5.certify_centroid(peer[k, :dd], peer[k, dd], max(V_peer, 1e-12), K)
                                     for k in range(K)]
                            w1, cert = v5.risk_coupled_update(w0, xl, yl, cents)
                            p0, p1 = v5.predict(w0, xte), v5.predict(w1, xte)
                            acc = cert.applied and paired_gate(ya, v5.predict(w0, xa), v5.predict(w1, xa))
                            rows.append({**base, 'eps': e, 'method': 'riskcoupled_v5_local', **metrics(yte, p0),
                                         'accepted': np.nan})
                            rows.append({**base, 'eps': e, 'method': 'riskcoupled_v5+gate',
                                         **metrics(yte, p1 if acc else p0), 'accepted': float(acc)})
            print(f'd={dd} rep={r} done, rows={len(rows)}, {time.time() - t0:.0f}s', flush=True)
    if SAVE is not None:
        np.savez_compressed(out.with_name(out.stem + '_preds.npz'), preds=np.array(SAVE, dtype=object))
    pd.DataFrame(rows).to_csv(out, index=False)
    pd.DataFrame(diag_rows).to_csv(out.with_name(out.stem + '_classdiag.csv'), index=False)
    out.with_name(out.stem + '_config.json').write_text(json.dumps({**vars(a), 'features_meta': meta}, indent=1))


UNIT = None


def unit_packet(x, y, units, clip, sigma, rng):
    """Privacy-unit (e.g. patient) packet: one jointly clipped (sum, count) vector per unit + Gaussian noise."""
    from trustfed_v5.privacy import one_unit_vectors
    pk = one_unit_vectors(x, y, units, K, clip).sum(0).reshape(K, x.shape[1] + 1)
    return pk + (rng.normal(0.0, sigma, pk.shape) if sigma > 0 else 0.0)


def offset_corrected(peer, xl, yl, counts, V, dd, min_snr=3.0):
    """Shift every usable peer class mean by delta = local grand mean - sum_k pi_k p_k,
    with pi_k the target's own class proportions (post-processing of released packets)."""
    ok = np.array([V == 0 or peer[k, dd] > min_snr * math.sqrt(V) for k in range(K)])
    pk = np.array([peer[k, :dd] / peer[k, dd] if ok[k] else np.zeros(dd) for k in range(K)])
    pres = (counts > 0) & ok
    out = peer.copy()
    if pres.sum() == 0:
        return out, ok
    pi = counts[pres] / counts[pres].sum()
    m_loc = np.vstack([xl[yl == k].mean(0) for k in np.where(pres)[0]])
    delta = pi @ m_loc - pi @ pk[pres]
    for k in np.where(ok)[0]:
        out[k, :dd] = (pk[k] + delta) * peer[k, dd]
    return out, ok


def local_sep2(xl, yl, counts):
    ms = [xl[yl == k].mean(0) for k in range(K) if counts[k] >= 2]
    if len(ms) < 2:
        return 0.05
    D = [float(((a - b) ** 2).sum()) for i, a in enumerate(ms) for b in ms[i + 1:]]
    return float(np.median(D))


def within_class_eig(xl, yl, counts):
    from sklearn.covariance import LedoitWolf
    resid = np.vstack([xl[yl == k] - xl[yl == k].mean(0) for k in range(K) if counts[k] > 0])
    S = LedoitWolf(assume_centered=True).fit(resid).covariance_ if len(resid) > 2 else         np.eye(xl.shape[1]) / xl.shape[1]
    return np.linalg.eigh(S)


def realized_errors(mloc, proto, xtest_k, n_local):
    """Unbiased realized prototype errors against the official-test class mean."""
    nt = len(xtest_k)
    if nt < 20 or proto is None:
        return {'n_test': nt, 'err_fused': np.nan, 'err_local': np.nan}
    mt = xtest_k.mean(0)
    vt = local_mean_variance(mt, nt)
    ef = float(((proto - mt) ** 2).sum() - vt)
    el = float(((mloc - mt) ** 2).sum() - vt) if mloc is not None and n_local >= 1 else np.nan
    return {'n_test': nt, 'err_fused': ef, 'err_local': el}


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--dims', type=int, nargs='+', default=[64])
    ap.add_argument('--eps', nargs='+', default=['0.25', '0.5', '1', '2', '4', '8', 'inf'])
    ap.add_argument('--budgets', nargs='+', default=['16', '32', '64', '128', '256', 'all'])
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--delta', type=float, default=1e-5)
    ap.add_argument('--v5', action='store_true')
    ap.add_argument('--pooled-lr', action='store_true')
    ap.add_argument('--native-lr', action='store_true')
    ap.add_argument('--dev', action='store_true', help='evaluate on a development split of official train')
    ap.add_argument('--unit', choices=['record', 'patient'], default='record')
    ap.add_argument('--clip', type=float, default=10 * math.sqrt(2))
    ap.add_argument('--ensemble', action='store_true', help='Deviation 3: probability-averaging ensembles')
    ap.add_argument('--save-preds', action='store_true', help='store per-record test predictions (row order)')
    args = ap.parse_args()
    if args.save_preds:
        SAVE = []
    run(args)
