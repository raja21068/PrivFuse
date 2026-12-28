"""Deviation-4 extension experiments (see protocol/V6_PREREGISTERED_ANALYSIS_PLAN.md).

Modes
  main : clinical metrics (bAcc, macro-F1, macro-AUROC, ECE, melanoma sens/spec), prototype-anchored LR,
         DP-FedAvg + fine-tuning, timing; optional CSPRNG noise (--secure-noise).
  sens : sensitivity analyses (delta, absent-class prior, covariance estimator, LR regularisation, #peers).
Seeds, splits and packets replicate scripts/v6_run_experiments.py exactly, so shared methods can be checked
against results/v6/final.
"""
import argparse
import importlib.util
import json
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import OAS, LedoitWolf
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.metrics import balanced_accuracy_score, f1_score, matthews_corrcoef, roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from trustfed_v6.fusion import (absent_class_prototype, analytic_gaussian_sigma,  # noqa: E402
                                fuse_class_spectral, release_packet, SENSITIVITY)
from trustfed_v6.heads import anchored_lr, dp_fedavg, proba as head_proba  # noqa: E402
from trustfed_v5.privacy import gaussian_secure  # noqa: E402

spec = importlib.util.spec_from_file_location('runner', HERE.parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
K = R.K
warnings.filterwarnings('ignore')


# --------------------------------------------------------------------------- classifiers
class LDA:
    """Same algebra as trustfed_v6.fusion.PrototypeLDA, with a selectable covariance estimator/prior."""

    def __init__(self, protos, xl, yl, counts, cov='lw', absent_mass=0.05):
        d = xl.shape[1]
        resid = np.vstack([xl[yl == k] - xl[yl == k].mean(0) for k in range(K) if counts[k] > 0])
        if cov == 'iso' or len(resid) < 3:
            prec = np.eye(d) / max(resid.var(axis=0).mean(), 1e-6) if len(resid) else np.eye(d)
        elif cov == 'oas':
            prec = OAS(assume_centered=True).fit(resid).precision_
        else:
            prec = LedoitWolf(assume_centered=True).fit(resid).precision_
        valid = np.array([p is not None for p in protos])
        M = np.vstack([p if p is not None else np.zeros(d) for p in protos])
        w = np.where(counts > 0, 1.0, absent_mass)
        self.A = M @ prec
        self.b = -0.5 * np.einsum('kd,kd->k', self.A, M) + np.log(w / w.sum())
        self.b[~valid] = -np.inf

    def scores(self, x):
        return x @ self.A.T + self.b

    def proba(self, x):
        S = self.scores(x)
        S = S - S.max(1, keepdims=True)
        E = np.exp(S)
        return E / E.sum(1, keepdims=True)

    def theta(self):
        return np.hstack([self.A, np.where(np.isfinite(self.b), self.b, -50.0)[:, None]])


def eig(xl, yl, counts, cov='lw'):
    resid = np.vstack([xl[yl == k] - xl[yl == k].mean(0) for k in range(K) if counts[k] > 0])
    if len(resid) <= 2:
        return np.linalg.eigh(np.eye(xl.shape[1]) / xl.shape[1])
    if cov == 'oas':
        S = OAS(assume_centered=True).fit(resid).covariance_
    elif cov == 'iso':
        S = np.eye(xl.shape[1]) * resid.var(axis=0).mean()
    else:
        S = LedoitWolf(assume_centered=True).fit(resid).covariance_
    return np.linalg.eigh(S)


def privfuse_protos(xl, yl, counts, peer, V, dd, evals, evecs):
    peer_oc, _ = R.offset_corrected(peer, xl, yl, counts, V, dd)
    sep2 = R.local_sep2(xl, yl, counts)
    out = []
    for k in range(K):
        mloc = xl[yl == k].mean(0) if counts[k] else None
        if counts[k] >= 1:
            pr, _ = fuse_class_spectral(mloc, int(counts[k]), peer_oc[k, :dd], peer_oc[k, dd], V, evals, evecs)
        else:
            pr = absent_class_prototype(peer_oc[k, :dd], peer_oc[k, dd], V, sep2, rule='raw')
        out.append(pr)
    return out


def global_protos(glob, V, dd):
    return [glob[k, :dd] / glob[k, dd] if (V == 0 or glob[k, dd] > 3 * math.sqrt(V)) else None for k in range(K)]


def lr_proba(xl, yl, xte, C=1.0, cv=False):
    P = np.zeros((len(xte), K))
    labs = np.unique(yl)
    if len(labs) < 2:
        P[:, labs[0]] = 1.0
        return P
    if cv and np.bincount(yl)[labs].min() >= 3:
        clf = LogisticRegressionCV(Cs=[0.01, 0.1, 1, 10, 100], cv=3, class_weight='balanced', max_iter=3000,
                                   scoring='balanced_accuracy').fit(xl, yl)
    else:
        clf = LogisticRegression(C=C, class_weight='balanced', max_iter=3000).fit(xl, yl)
    P[:, clf.classes_] = clf.predict_proba(xte)
    return P


# --------------------------------------------------------------------------- metrics
def full_metrics(y, P, calibrated=True):
    pred = P.argmax(1)
    labels = np.unique(y)
    out = dict(bacc=balanced_accuracy_score(y, pred),
               macro_f1=f1_score(y, pred, labels=labels, average='macro', zero_division=0),
               acc=float(np.mean(pred == y)), mcc=float(matthews_corrcoef(y, pred)))
    aucs = []
    for k in labels:
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk) and np.isfinite(P[:, k]).all():
            aucs.append(roc_auc_score(yk, P[:, k]))
    out['macro_auroc'] = float(np.mean(aucs)) if aucs else np.nan
    if calibrated:
        conf, corr = P.max(1), (pred == y).astype(float)
        bins = np.minimum((conf * 15).astype(int), 14)
        out['ece'] = float(sum(abs(corr[bins == b].mean() - conf[bins == b].mean()) * (bins == b).mean()
                               for b in range(15) if (bins == b).any()))
    else:
        out['ece'] = np.nan
    mel = y == 0
    out['mel_sens'] = float(np.mean(pred[mel] == 0)) if mel.any() else np.nan
    out['mel_spec'] = float(np.mean(pred[~mel] != 0)) if (~mel).any() else np.nan
    return out


def softmax_rows(S):
    S = np.where(np.isfinite(S), S, -1e9)
    S = S - S.max(1, keepdims=True)
    E = np.exp(S)
    return E / E.sum(1, keepdims=True)


# --------------------------------------------------------------------------- main
def run(a):
    z = np.load(a.features)
    meta = json.loads(str(z['meta']))
    X0, Y, CEN, TEST = z['x'], z['y'], z['center'], z['official_test']
    out = Path(a.out)
    if out.exists():
        raise SystemExit(f'Refusing to overwrite {out}')
    X = R.project(X0, a.d)
    dd = X.shape[1]
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    if a.dev:
        for c in centers:
            idx = np.random.default_rng([int(c), 2026]).permutation(tr[c])
            n_dev = int(round(0.25 * len(idx)))
            te[c], tr[c] = np.sort(idx[:n_dev]), np.sort(idx[n_dev:])
    eps_grid = [float(e) for e in a.eps]
    budgets = [None if b == 'all' else int(b) for b in a.budgets]
    rows, conf = [], {}
    t0 = time.time()
    for r in range(a.reps):
        split = {}
        for c in centers:
            idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            n_aud = int(round(0.3 * len(idx)))
            split[c] = (idx[n_aud:], idx[:n_aud])
        deltas = a.deltas if a.mode == 'sens' else [a.delta]
        packets = {}
        for dl in deltas:
            for e in eps_grid:
                sigma = 0.0 if math.isinf(e) else analytic_gaussian_sigma(e, dl)
                prng = np.random.default_rng([r, int(1000 * min(e, 1e6)), 99, dd])
                if a.secure_noise and sigma > 0:
                    pk = {}
                    for c in centers:
                        clean = release_packet(X[tr[c]], Y[tr[c]], K, 0.0, prng)
                        pk[c] = clean + gaussian_secure(clean.shape, sigma)
                else:
                    pk = {c: release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers}
                packets[(dl, e)] = (sigma, pk)
        for c in centers:
            pool, _ = split[c]
            xte, yte = X[te[c]], Y[te[c]]
            peers = [j for j in centers if j != c]
            for nb in budgets:
                loc = pool if nb is None or nb >= len(pool) else \
                    np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                counts = np.bincount(yl, minlength=K)
                base = dict(encoder=meta['encoder'], phase='dev' if a.dev else 'test', d=dd, center=int(c), rep=r,
                            n_budget=len(loc), budget_label='all' if nb is None else str(nb),
                            secure_noise=bool(a.secure_noise))
                if a.mode == 'main':
                    main_block(a, rows, conf, base, xl, yl, counts, xte, yte, X, Y, tr, peers, c, packets,
                               eps_grid, dd, r, nb)
                else:
                    sens_block(a, rows, base, xl, yl, counts, xte, yte, peers, c, packets, eps_grid, dd, r)
        print(f'rep {r} done rows={len(rows)} {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    if conf:
        np.savez_compressed(out.with_name(out.stem + '_confusion.npz'),
                            **{k: v for k, v in conf.items()})
    out.with_name(out.stem + '_config.json').write_text(json.dumps({**vars(a), 'features_meta': meta}, indent=1))


def main_block(a, rows, conf, base, xl, yl, counts, xte, yte, X, Y, tr, peers, c, packets, eps_grid, dd, r, nb):
    def add(e, method, P, sec, calibrated=True):
        rows.append({**base, 'eps': e, 'method': method, 'sec': sec, **full_metrics(yte, P, calibrated)})
        if e == 1.0 and base['budget_label'] == '64':
            key = f'{method}__c{c}'
            cm = np.zeros((K, K), int)
            np.add.at(cm, (yte, P.argmax(1)), 1)
            conf[key] = conf.get(key, 0) + cm

    t = time.perf_counter()
    P_lr = lr_proba(xl, yl, xte)
    s_lr = time.perf_counter() - t
    t = time.perf_counter()
    evals, evecs = eig(xl, yl, counts)
    lda_loc = LDA([xl[yl == k].mean(0) if counts[k] else None for k in range(K)], xl, yl, counts)
    P_lda = lda_loc.proba(xte)
    s_lda = time.perf_counter() - t
    t = time.perf_counter()
    th_loc = anchored_lr(xl, yl, K, lda_loc.theta())
    P_alr_loc = head_proba(th_loc, xte)
    s_alr = time.perf_counter() - t
    fed_cache = {}
    for e in eps_grid:
        rows_e = [('local_lr', P_lr, s_lr), ('local_lda', P_lda, s_lda), ('anchored_lr_local', P_alr_loc, s_alr + s_lda)]
        sigma, pk = packets[(a.delta, e)]
        V = sigma ** 2 * len(peers)
        peer = sum(pk[j] for j in peers)
        glob = sum(pk[j] for j in pk)
        t = time.perf_counter()
        pl = privfuse_protos(xl, yl, counts, peer, V, dd, evals, evecs)
        lda_pf = LDA(pl, xl, yl, counts)
        P_pf = lda_pf.proba(xte)
        s_pf = time.perf_counter() - t + s_lda
        t = time.perf_counter()
        P_alr_pf = head_proba(anchored_lr(xl, yl, K, lda_pf.theta()), xte)
        s_alr_pf = time.perf_counter() - t + s_pf
        gl = global_protos(glob, sigma ** 2 * len(pk), dd)
        P_g = LDA(gl, xl, yl, counts).proba(xte)
        G = np.vstack([p / max(np.linalg.norm(p), 1e-12) if p is not None else np.full(dd, np.nan) for p in gl])
        S = xte @ np.nan_to_num(G, nan=0.0).T
        S[:, np.isnan(G).any(1)] = -np.inf
        rows_e += [('privfuse_oc', P_pf, s_pf), ('anchored_lr_privfuse', P_alr_pf, s_alr_pf),
                   ('dp_global_lda', P_g, np.nan)]
        for m, P, s in rows_e:
            add(e, m, P, s)
        add(e, 'dppl_cosine', softmax_rows(S), np.nan, calibrated=False)
        if a.fed:
            t = time.perf_counter()
            sites = [(X[tr[j]], Y[tr[j]]) for j in peers] + [(xl, yl)]
            frng = np.random.default_rng([r, int(c), 0 if base['budget_label'] == 'all' else int(nb),
                                          int(1000 * min(e, 1e6)), 55])
            thg = dp_fedavg(sites, K, e, a.delta, a.fed_T, a.fed_lr, frng)
            P_ft = head_proba(anchored_lr(xl, yl, K, thg), xte)
            add(e, 'dpfedavg_ft' if np.isfinite(e) else 'fedavg_ft', P_ft, time.perf_counter() - t)
            add(e, 'dpfedavg_global' if np.isfinite(e) else 'fedavg_global', head_proba(thg, xte), np.nan)


def sens_block(a, rows, base, xl, yl, counts, xte, yte, peers, c, packets, eps_grid, dd, r):
    def add(e, method, variant, P):
        m = full_metrics(yte, P)
        rows.append({**base, 'eps': e, 'method': method, 'variant': variant, 'bacc': m['bacc'],
                     'macro_f1': m['macro_f1']})

    for C in (0.1, 1.0, 10.0):
        P = lr_proba(xl, yl, xte, C=C)
        for e in eps_grid:
            add(e, 'local_lr', f'C={C:g}', P)
    P = lr_proba(xl, yl, xte, cv=True)
    for e in eps_grid:
        add(e, 'local_lr', 'C=innerCV', P)
    for cov in ('lw', 'oas', 'iso'):
        ev = eig(xl, yl, counts, cov)
        Pl = LDA([xl[yl == k].mean(0) if counts[k] else None for k in range(K)], xl, yl, counts, cov=cov).proba(xte)
        for e in eps_grid:
            add(e, 'local_lda', f'cov={cov}', Pl)
            sigma, pk = packets[(a.delta, e)]
            V = sigma ** 2 * len(peers)
            pl = privfuse_protos(xl, yl, counts, sum(pk[j] for j in peers), V, dd, *ev)
            add(e, 'privfuse_oc', f'cov={cov}', LDA(pl, xl, yl, counts, cov=cov).proba(xte))
            if cov == 'lw':
                for am in (0.01, 0.2):
                    add(e, 'privfuse_oc', f'absent={am:g}', LDA(pl, xl, yl, counts, absent_mass=am).proba(xte))
                    add(e, 'local_lda', f'absent={am:g}',
                        LDA([xl[yl == k].mean(0) if counts[k] else None for k in range(K)], xl, yl, counts,
                            absent_mass=am).proba(xte))
                for dl in a.deltas:
                    if dl == a.delta:
                        continue
                    s2, pk2 = packets[(dl, e)]
                    V2 = s2 ** 2 * len(peers)
                    pl2 = privfuse_protos(xl, yl, counts, sum(pk2[j] for j in peers), V2, dd, *ev)
                    add(e, 'privfuse_oc', f'delta={dl:g}', LDA(pl2, xl, yl, counts).proba(xte))
                prng = np.random.default_rng([r, int(c), 31])
                for q in range(1, len(peers) + 1):
                    sub = sorted(prng.choice(peers, q, replace=False))
                    plq = privfuse_protos(xl, yl, counts, sum(pk[j] for j in sub), sigma ** 2 * q, dd, *ev)
                    add(e, 'privfuse_oc', f'peers={q}', LDA(plq, xl, yl, counts).proba(xte))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['main', 'sens'], default='main')
    ap.add_argument('--features', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--d', type=int, default=64)
    ap.add_argument('--eps', nargs='+', default=['0.25', '0.5', '1', '2', '4', '8', 'inf'])
    ap.add_argument('--budgets', nargs='+', default=['16', '32', '64', '128', '256', 'all'])
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--delta', type=float, default=1e-5)
    ap.add_argument('--deltas', type=float, nargs='+', default=[1e-5, 1e-6, 1e-8])
    ap.add_argument('--secure-noise', action='store_true')
    ap.add_argument('--fed', action='store_true')
    ap.add_argument('--fed-T', type=int, default=30)
    ap.add_argument('--fed-lr', type=float, default=2.0)
    ap.add_argument('--dev', action='store_true')
    run(ap.parse_args())
