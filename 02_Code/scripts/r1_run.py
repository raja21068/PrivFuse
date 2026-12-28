"""Revision R1 runner (protocol: 03_Evidence/protocol/R1_REVISION_PLAN.md). Run from 02_Code/.
Same splits, local samples and DP packets as v6_extended.py / kbs_eb_baseline.py when d=64 and proj seed=20261012.
core arms: local_lr, local_lda, count_fusion, dp_global_lda, dppl_cosine, eb_shrink, eb_shrink_oc, privfuse_oc,
           eb_maha, eb_maha_oc (scalar hierarchical weight with all error terms in the LDA metric Sigma^-1)
baselines: vpp_* (VPDR perturbation, one round), vppfree_* (NON-private subspace choice, full budget: diagnostic only),
           dpfedpft, dpfedpft_local (DP-FedPFT, one Gaussian per class), dpgh_g* (one-shot DP Gaussian head / LDA)
Each repetition has its own seeds, so repetitions run in parallel without changing results."""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import argparse
import importlib.util
import json
import math
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef

HERE = Path(__file__).resolve()


def _load(name):
    s = importlib.util.spec_from_file_location(name, HERE.parent / f'{name}.py')
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


EB = _load('kbs_eb_baseline')
E, R, K = EB.E, EB.R, EB.K
sig = E.analytic_gaussian_sigma
DELTA, BETA, RATIO, GAMMAS, NSYN = 1e-5, 0.2, 0.1, (0.1, 0.5, 0.9), 100


def metric(y, P):
    p = P.argmax(1)
    return dict(bacc=balanced_accuracy_score(y, p), mcc=float(matthews_corrcoef(y, p)))


def cosine(protos, x):
    d = x.shape[1]
    G = np.vstack([p / max(np.linalg.norm(p), 1e-12) if p is not None else np.full(d, np.nan) for p in protos])
    S = x @ np.nan_to_num(G, nan=0.0).T
    S[:, np.isnan(G).any(1)] = -np.inf
    return S


def count_fusion(xl, yl, counts, peer, V, d):
    out = []
    for k in range(K):
        nt, ok = peer[k, d], V == 0 or peer[k, d] > 3 * math.sqrt(V)
        m = xl[yl == k].mean(0) if counts[k] else None
        out.append((counts[k] * m + peer[k, :d]) / (counts[k] + nt) if ok and counts[k] else
                   (peer[k, :d] / nt if ok else m))
    return out


def eb_maha(xl, yl, counts, peer, V, d, ev, U, oc):
    """eb_protos with every squared error measured in the classifier metric Sigma^-1."""
    prec_ev = 1.0 / np.maximum(ev, 1e-12)
    if oc:
        peer, ok = R.offset_corrected(peer, xl, yl, counts, V, d)
    else:
        ok = np.array([peer[k, d] > 3 * math.sqrt(V) for k in range(K)])
    p = {k: peer[k, :d] / peer[k, d] for k in range(K) if ok[k]}
    comp, gaps = {}, []
    for k in range(K):
        if counts[k] >= 1 and ok[k]:
            m, N = xl[yl == k].mean(0), peer[k, d]
            vl, vp, vdp = d / counts[k], d / N, V * prec_ev.sum() / N ** 2
            comp[k] = (m, vl, vp, vdp)
            gaps.append(float(np.sum(prec_ev * (U.T @ (m - p[k])) ** 2)) - vl - vp - vdp)
    tau2 = max(0.0, float(np.mean(gaps))) if gaps else 0.0
    out = []
    for k in range(K):
        if k in comp:
            m, vl, vp, vdp = comp[k]
            out.append(m + vl / (vl + vp + vdp + tau2) * (p[k] - m))
        else:
            out.append(xl[yl == k].mean(0) if counts[k] else (p[k] if ok[k] else None))
    return out


def anova_scores(x, y):
    ks = np.unique(y)
    if len(ks) < 2 or len(y) <= len(ks):
        return np.zeros(x.shape[1])
    g = x.mean(0)
    intra = sum(((x[y == k] - x[y == k].mean(0)) ** 2).sum(0) for k in ks)
    inter = sum((y == k).sum() * (x[y == k].mean(0) - g) ** 2 for k in ks)
    return (inter / (len(ks) - 1)) / (intra / (len(y) - len(ks)) + 1e-8)


def vpp_packet(x, y, eps, rng, private=True, H=100.0):
    """VPDR's variance-adaptive perturbation (arXiv 2604.27833, Sec. 4.2; subspace ratio 0.2, budget split 0.1),
    adapted to a [sum, count] packet. Count noise equals the isotropic packet's; the two feature groups share the rest:
    aA^2/sA^2 + aB^2/sB^2 = 1/s^2, so the whole packet has the privacy of the isotropic one at the release budget."""
    d = x.shape[1]
    dA = int(round(BETA * d))
    sc = np.clip(anova_scores(x, y), 0, H)
    if private:
        e1, e2 = RATIO * eps, (1 - RATIO) * eps
        sc = sc + rng.laplace(0, 2 * dA * H / e1, d)
    else:
        e2 = eps
    A = np.zeros(d, bool)
    A[np.argsort(-sc, kind='stable')[:dA]] = True
    s, aA, aB = sig(e2, DELTA), math.sqrt(dA / d), math.sqrt(1 - dA / d)
    wA = aB / (aA + aB)
    z = x.copy()
    for g, r in ((A, aA), (~A, aB)):
        z[:, g] *= np.minimum(1.0, r / np.maximum(np.linalg.norm(z[:, g], axis=1), 1e-12))[:, None]
    out = np.zeros((K, d + 1))
    np.add.at(out[:, :d], y, z)
    out[:, d] = np.bincount(y, minlength=K)
    sd = np.where(A, s * aA / math.sqrt(wA), s * aB / math.sqrt(1 - wA))
    out[:, :d] += rng.normal(size=(K, d)) * sd
    out[:, d] += rng.normal(0, s, K)
    return out, s


def sym_noise(rng, d, s):
    N = np.triu(rng.normal(0, s / math.sqrt(2), (d, d)), 1)
    return N + N.T + np.diag(rng.normal(0, s, d))


def psd(S):
    ev, U = np.linalg.eigh((S + S.T) / 2)
    return (U * np.maximum(ev, 0)) @ U.T


def moments_packet(x, y, s, rng, per_class):
    """One Gaussian release of (sum x, count, sum xx^T); a unit-norm record changes it by sqrt(3) in L2
    (off-diagonal entries are counted twice, hence noise variance s^2/2 there)."""
    d = x.shape[1]
    S1, n = np.zeros((K, d)), np.bincount(y, minlength=K).astype(float)
    np.add.at(S1, y, x)
    S1 = S1 + rng.normal(0, s, S1.shape)
    n = n + rng.normal(0, s, K)
    if per_class:
        S2 = np.stack([x[y == k].T @ x[y == k] + sym_noise(rng, d, s) for k in range(K)])
    else:
        S2 = x.T @ x + sym_noise(rng, d, s)
    return S1, n, S2


def fedpft_synth(packets, s, d, rng):
    X, Y = [], []
    for S1, n, S2 in packets.values():
        for k in range(K):
            if n[k] <= 3 * s:
                continue
            m = S1[k] / n[k]
            C = psd(S2[k] / n[k] - np.outer(m, m))
            m = m / max(1.0, np.linalg.norm(m))
            ev, U = np.linalg.eigh(C)
            X.append(m + (rng.normal(size=(NSYN, d)) * np.sqrt(np.maximum(ev, 0))) @ U.T)
            Y.append(np.full(NSYN, k))
    return (np.vstack(X), np.concatenate(Y)) if X else (np.zeros((0, d)), np.zeros(0, int))


def lr_proba(x, y, xte):
    P = np.zeros((len(xte), K))
    if len(np.unique(y)) < 2:
        P[:, int(y[0]) if len(y) else 0] = 1
        return P
    c = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000).fit(x, y)
    P[:, c.classes_] = c.predict_proba(xte)
    return P


def gauss_head(packets, s, d, gamma):
    S1 = sum(p[0] for p in packets.values()); n = sum(p[1] for p in packets.values())
    S2 = sum(p[2] for p in packets.values())
    ok = n > 3 * s * math.sqrt(len(packets))
    if not ok.any():
        return None
    M = np.zeros((K, d)); M[ok] = S1[ok] / n[ok, None]
    C = psd((S2 - (M[ok].T * n[ok]) @ M[ok]) / n[ok].sum())
    C = (1 - gamma) * C + gamma * max(np.trace(C) / d, 1e-6) * np.eye(d)
    A = M @ np.linalg.inv(C)
    b = np.where(ok, -0.5 * np.einsum('kd,kd->k', A, M), -np.inf)
    return A, b


def one_rep(job):
    a, r = job
    z = np.load(a['features'])
    X, Y, CEN, TEST = R.project(z['x'], a['d'], a['proj_seed']), z['y'], z['center'], z['official_test']
    d = X.shape[1]
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    te = {c: np.where((CEN == c) & TEST)[0] for c in centers}
    if a['dev']:
        for c in centers:
            i = np.random.default_rng([int(c), 2026]).permutation(tr[c])
            n = int(round(0.25 * len(i)))
            te[c], tr[c] = np.sort(i[:n]), np.sort(i[n:])
    rows = []
    for e in a['eps']:
        sigma = sig(e, DELTA)
        g = np.random.default_rng([r, int(1000 * e), 99, d])
        pk = {c: E.release_packet(X[tr[c]], Y[tr[c]], K, sigma, g) for c in centers}
        B = {}
        if a['baselines']:
            s3 = sig(e, DELTA, math.sqrt(3))
            q = lambda t: np.random.default_rng([r, int(1000 * e), t, d])
            for nm, pv, t in (('vpp', True, 201), ('vppfree', False, 202)):
                gq = q(t)
                B[nm] = {c: vpp_packet(X[tr[c]], Y[tr[c]], e, gq, pv) for c in centers}
            gq = q(203); pc = {c: moments_packet(X[tr[c]], Y[tr[c]], s3, gq, True) for c in centers}
            Xs, Ys = fedpft_synth(pc, s3, d, q(204))
            gq = q(205); po = {c: moments_packet(X[tr[c]], Y[tr[c]], s3, gq, False) for c in centers}
            heads = {gm: gauss_head(po, s3, d, gm) for gm in GAMMAS}
            Pall = lr_proba(Xs, Ys, np.vstack([X[te[c]] for c in centers]))
            cut = np.cumsum([0] + [len(te[c]) for c in centers])
            Ppft = {c: Pall[cut[i]:cut[i + 1]] for i, c in enumerate(centers)}
        for c in centers:
            i = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            pool, xte, yte = i[int(round(0.3 * len(i))):], X[te[c]], Y[te[c]]
            peers = [j for j in centers if j != c]
            peer, glob = sum(pk[j] for j in peers), sum(pk[j] for j in pk)
            V, VG = sigma ** 2 * len(peers), sigma ** 2 * len(pk)
            for nb in a['budgets']:
                loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), nb, 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                n = np.bincount(yl, minlength=K)
                ev, U = E.eig(xl, yl, n)
                lda = lambda P: E.LDA(P, xl, yl, n).proba(xte)
                gl = E.global_protos(glob, VG, d)
                out = {'local_lr': lr_proba(xl, yl, xte),
                       'local_lda': lda([xl[yl == k].mean(0) if n[k] else None for k in range(K)]),
                       'count_fusion': lda(count_fusion(xl, yl, n, peer, V, d)),
                       'dp_global_lda': lda(gl), 'dppl_cosine': cosine(gl, xte),
                       'eb_shrink': lda(EB.eb_protos(xl, yl, n, peer, V, d, ev, False)),
                       'eb_shrink_oc': lda(EB.eb_protos(xl, yl, n, peer, V, d, ev, True)),
                       'privfuse_oc': lda(E.privfuse_protos(xl, yl, n, peer, V, d, ev, U)),
                       'eb_maha': lda(eb_maha(xl, yl, n, peer, V, d, ev, U, False)),
                       'eb_maha_oc': lda(eb_maha(xl, yl, n, peer, V, d, ev, U, True))}
                for nm in ('vpp', 'vppfree') if a['baselines'] else ():
                    s = B[nm][c][1]
                    pr, gb = sum(B[nm][j][0] for j in peers), sum(B[nm][j][0] for j in centers)
                    vg = E.global_protos(gb, s ** 2 * len(centers), d)
                    out[nm + '_count'] = lda(count_fusion(xl, yl, n, pr, s ** 2 * len(peers), d))
                    out[nm + '_global'], out[nm + '_dppl'] = lda(vg), cosine(vg, xte)
                if a['baselines']:
                    out['dpfedpft'] = Ppft[c]
                    out['dpfedpft_local'] = lr_proba(np.vstack([Xs, xl]), np.concatenate([Ys, yl]), xte)
                    for gm, h in heads.items():
                        out[f'dpgh_g{gm}'] = xte @ h[0].T + h[1] if h else np.zeros((len(xte), K))
                for m, P in out.items():
                    rows.append(dict(d=d, proj_seed=a['proj_seed'], center=int(c), rep=r, eps=e, budget_label=nb,
                                     method=m, **metric(yte, P)))
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--features', required=True); p.add_argument('--out', required=True)
    p.add_argument('--d', type=int, default=64); p.add_argument('--proj-seed', type=int, default=20261012)
    p.add_argument('--eps', type=float, nargs='+', default=[1.0])
    p.add_argument('--budgets', type=int, nargs='+', default=[16, 64])
    p.add_argument('--reps', type=int, default=20); p.add_argument('--workers', type=int, default=10)
    p.add_argument('--baselines', action='store_true'); p.add_argument('--dev', action='store_true')
    a = vars(p.parse_args())
    out = Path(a['out'])
    if out.exists():
        raise SystemExit(f'refusing to overwrite {out}')
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a['workers']) as ex:
        rows = [q for part in ex.map(one_rep, [(a, r) for r in range(a['reps'])]) for q in part]
    pd.DataFrame(rows).to_csv(out, index=False)
    out.with_suffix('.json').write_text(json.dumps({**a, 'K': K}, indent=1))
    print('wrote', out, len(rows), flush=True)


if __name__ == '__main__':
    main()
