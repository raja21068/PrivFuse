"""v7 real-data runner (plan items C, B, D, K). Splits/packets replicate v6 exactly (same seeds).

Methods (all prototype methods share an LDA whose covariance equals the fusion covariance):
  local_lr, local_lda_<cov>
  pf_<cov>_<alloc>[_dc]   PrivFuse with covariance cov in {lw, iso, diag, lowrank, pool}, shift allocation
                          alloc in {prop, shared}, offset correction always on; _dc = dependence-corrected weights
  scalar_eb               gap-based scalar shrinkage (v6 'shrink_dp'), inverse_var (no shift term),
  peer_sim                per-peer inverse-error weighting with per-peer gap-based shift estimates
  oracle_scalar, oracle_spectral   diagnostic ceilings using test-set class means (NOT feasible)
  dp_global_lda, dppl_cosine       references
Per (site, n_b, eps) the decision features pre_score / post_score are stored on the pf rows.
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
from sklearn.covariance import LedoitWolf
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, matthews_corrcoef, roc_auc_score

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1] / 'src'))
from trustfed_v6.fusion import (analytic_gaussian_sigma, fuse_class, fuse_class_spectral,  # noqa: E402
                                release_packet, shared_shift_profile)
from trustfed_v6.theory import offset_corrected_components, oracle_weight  # noqa: E402

spec = importlib.util.spec_from_file_location('runner', HERE.parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec)
spec.loader.exec_module(R)
K = R.K
warnings.filterwarnings('ignore')
COVS = ['lw', 'iso', 'diag', 'lowrank', 'pool']


def cov_estimate(resid, kind, pool_resid=None, rank=8):
    d = resid.shape[1]
    if kind == 'pool':
        resid = pool_resid
        kind = 'lw'
    if len(resid) < 3:
        return np.eye(d) / d * 0.15
    if kind == 'lw':
        return LedoitWolf(assume_centered=True).fit(resid).covariance_
    v = resid.var(0)
    if kind == 'iso':
        return np.eye(d) * max(v.mean(), 1e-6)
    if kind == 'diag':
        return np.diag(np.maximum(v, 1e-6) * 0.5 + 0.5 * v.mean())   # diagonal, half-shrunk to its mean
    S = resid.T @ resid / len(resid)
    ev, U = np.linalg.eigh(S)
    r = int(min(rank, max(1, len(resid) - 1)))
    top = slice(d - r, d)
    rest = max(float(ev[:d - r].mean()), 1e-6)
    lam = np.full(d, rest)
    lam[top] = np.maximum(ev[top], rest)
    return (U * lam) @ U.T


def residuals(x, y, counts):
    return np.vstack([x[y == k] - x[y == k].mean(0) for k in range(K) if counts[k] > 0])


class LDA:
    def __init__(self, protos, cov, counts, absent_mass=0.05):
        d = cov.shape[0]
        prec = np.linalg.inv(cov)
        valid = np.array([p is not None for p in protos])
        M = np.vstack([p if p is not None else np.zeros(d) for p in protos])
        w = np.where(counts > 0, 1.0, absent_mass)
        self.A = M @ prec
        self.b = -0.5 * np.einsum('kd,kd->k', self.A, M) + np.log(w / w.sum())
        self.b[~valid] = -np.inf

    def proba(self, x):
        S = x @ self.A.T + self.b
        S = S - S.max(1, keepdims=True)
        E = np.exp(S)
        return E / E.sum(1, keepdims=True)


def metr(y, P):
    pred = P.argmax(1)
    out = dict(bacc=balanced_accuracy_score(y, pred), mcc=float(matthews_corrcoef(y, pred)))
    aucs = [roc_auc_score((y == k).astype(int), P[:, k]) for k in np.unique(y) if 0 < (y == k).sum() < len(y)]
    out['macro_auroc'] = float(np.mean(aucs)) if aucs else np.nan
    return out


def privfuse(xl, yl, counts, peer, V, dd, ev, U, alloc, dc):
    """Offset-corrected direction-wise fusion; returns prototypes and post-release relative gain estimate."""
    peer_oc, ok = R.offset_corrected(peer, xl, yl, counts, V, dd)
    obs = (counts > 0) & ok
    nO = counts[obs].sum()
    pi = np.where(obs, counts / max(nO, 1), 0.0)
    Nt = peer[:, dd]
    mloc = [xl[yl == k].mean(0) if counts[k] else None for k in range(K)]
    prof = None
    if alloc == 'shared':
        prof = shared_shift_profile([mloc[k] if obs[k] else None for k in range(K)], list(counts),
                                    [peer_oc[k, :dd] for k in range(K)], list(Nt), V, ev, U)
    lam = np.maximum(ev, 1e-12)
    protos, gain, vloc = [], 0.0, 0.0
    for k in range(K):
        if counts[k] >= 1 and ok[k]:
            if dc and obs[k]:
                A, B, C = offset_corrected_components(lam, lam, counts.astype(float), np.maximum(Nt, 1e-9), V,
                                                      pi, nO, None, k)
                g = U.T @ (mloc[k] - peer_oc[k, :dd] / Nt[k])
                excess = max(0.0, float(g @ g) - float(np.sum(A + B - 2 * C)))
                share = prof / prof.sum() if prof is not None else lam / lam.sum()
                Bt = B + excess * share
                w = oracle_weight(A, Bt, C)
                pr = mloc[k] + U @ (w * (U.T @ (peer_oc[k, :dd] / Nt[k] - mloc[k])))
                gain += float(np.sum(A - ((1 - w) ** 2 * A + w ** 2 * Bt + 2 * w * (1 - w) * C)))
                vloc += float(np.sum(A))
            else:
                pr, dg = fuse_class_spectral(mloc[k], int(counts[k]), peer_oc[k, :dd], Nt[k], V, ev, U,
                                             shift_profile=prof)
                if np.isfinite(dg.forecast_gain):
                    gain += dg.forecast_gain
                    vloc += dg.v_local
        elif counts[k] >= 1:
            pr = mloc[k]
        elif ok[k]:
            pr = peer_oc[k, :dd] / Nt[k]
        else:
            pr = None
        protos.append(pr)
    return protos, (gain / vloc if vloc > 0 else 0.0)


def pre_release_score(counts, peer_counts_public, mu2, V, dd):
    """Eq.(5): local-error-weighted upper bound on the removable fraction of prototype error."""
    num = den = 0.0
    for k in range(K):
        if counts[k] >= 2 and peer_counts_public[k] > 0:
            vL = max(1 - mu2[k], 1e-6) / counts[k]
            vD = V * (dd + 1) / peer_counts_public[k] ** 2
            num += vL / (1 + vD / vL)
            den += vL
    return num / den if den > 0 else 0.0


def sigmoid(v):
    return 1.0 / (1.0 + math.exp(-v))


def logit(v):
    v = min(max(v, 1e-4), 1 - 1e-4)
    return math.log(v / (1 - v))


def matched_spec(P_aud, y_aud, P_te, y_te, pos, spec=0.85):
    """Threshold on P[:, pos] chosen on the audit pool for the target specificity; test sens/spec."""
    neg = P_aud[y_aud != pos, pos]
    if len(neg) == 0 or (y_te == pos).sum() == 0 or (y_te != pos).sum() == 0:
        return dict(ms_sens=np.nan, ms_spec=np.nan)
    t = np.quantile(neg, spec)
    pr = P_te[:, pos] > t
    return dict(ms_sens=float(pr[y_te == pos].mean()), ms_spec=float((~pr[y_te != pos]).mean()))


SAVED = []


def run(a):
    FROZEN = json.loads(Path(a.frozen).read_text()) if a.frozen else None
    z = np.load(a.features)
    meta = json.loads(str(z['meta']))
    X0, Y, CEN, TEST = z['x'], z['y'], z['center'], z['official_test']
    out = Path(a.out)
    if out.exists():
        raise SystemExit('refusing to overwrite')
    X = R.project(X0, 64)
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
    rows = []
    t0 = time.time()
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
            pool, aud = split[c]
            xte, yte = X[te[c]], Y[te[c]]
            xa, ya = X[aud], Y[aud]
            peers = [j for j in centers if j != c]
            peer_clean = sum(release_packet(X[tr[j]], Y[tr[j]], K, 0.0, None) for j in peers)
            peer_counts_public = peer_clean[:, dd]
            mu_test = {k: xte[yte == k].mean(0) for k in np.unique(yte)}
            pool_resid = residuals(X[pool], Y[pool], np.bincount(Y[pool], minlength=K))
            for nb in budgets:
                loc = pool if nb is None or nb >= len(pool) else \
                    np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                counts = np.bincount(yl, minlength=K)
                base = dict(dataset=meta['dataset'], phase='dev' if a.dev else 'test', center=int(c), rep=r,
                            n_budget=len(loc), budget_label='all' if nb is None else str(nb))
                res = residuals(xl, yl, counts)
                covs = {cv: cov_estimate(res, cv, pool_resid) for cv in COVS}
                eigs = {cv: np.linalg.eigh(S) for cv, S in covs.items()}
                mloc = [xl[yl == k].mean(0) if counts[k] else None for k in range(K)]
                mu2 = np.array([float(m @ m) if m is not None else 0.85 for m in mloc])
                # epsilon-independent
                clf = LogisticRegression(C=1.0, class_weight='balanced', max_iter=3000)
                P_lr = np.zeros((len(xte), K)); P_lr_a = np.zeros((len(xa), K))
                if len(np.unique(yl)) > 1:
                    clf.fit(xl, yl); P_lr[:, clf.classes_] = clf.predict_proba(xte)
                    P_lr_a[:, clf.classes_] = clf.predict_proba(xa)
                else:
                    P_lr[:, yl[0]] = 1; P_lr_a[:, yl[0]] = 1
                indep = {'local_lr': P_lr}
                for cv in COVS:
                    indep[f'local_lda_{cv}'] = LDA(mloc, covs[cv], counts).proba(xte)
                for e in eps_grid:
                    sigma, pk = packets[e]
                    V = sigma ** 2 * len(peers)
                    peer = sum(pk[j] for j in peers)
                    glob = sum(pk[j] for j in pk)
                    for m_, P in indep.items():
                        rows.append({**base, 'eps': e, 'method': m_, **metr(yte, P)})
                    pre = pre_release_score(counts, peer_counts_public, mu2, V, dd)
                    for cv in COVS:
                        ev, U = eigs[cv]
                        for alloc in ('prop', 'shared'):
                            for dc in (False, True):
                                pl, post = privfuse(xl, yl, counts, peer, V, dd, ev, U, alloc, dc)
                                rows.append({**base, 'eps': e, 'method': f'pf_{cv}_{alloc}' + ('_dc' if dc else ''),
                                             'pre_score': pre, 'post_score': post,
                                             **metr(yte, LDA(pl, covs[cv], counts).proba(xte))})
                    if FROZEN is not None:
                        nnum = 10 ** 6 if nb is None else nb
                        cv = 'iso' if nnum <= FROZEN['n_star'] else 'lw'
                        ev, U = eigs[cv]
                        pl, post = privfuse(xl, yl, counts, peer, V, dd, ev, U, FROZEN['alloc'], FROZEN['dc'])
                        lda = LDA(pl, covs[cv], counts)
                        P_pf = lda.proba(xte)
                        dp_, dq_ = FROZEN['decision_post'], FROZEN['decision_pre']
                        ln = math.log(min(len(loc), 4000))
                        prob_post = sigmoid(dp_['intercept'] + dp_['coef'][0] * logit(post) + dp_['coef'][1] * ln)
                        prob_pre = sigmoid(dq_['intercept'] + dq_['coef'][0] * logit(pre) + dq_['coef'][1] * ln)
                        m_pf = metr(yte, P_pf); m_lr = metr(yte, P_lr)
                        ms_pf = matched_spec(lda.proba(xa), ya, P_pf, yte, a.pos_class)
                        ms_lr = matched_spec(P_lr_a, ya, P_lr, yte, a.pos_class)
                        rows.append({**base, 'eps': e, 'method': 'privfuse_v7', 'pre_score': pre, 'post_score': post,
                                     'p_benefit_post': prob_post, 'p_benefit_pre': prob_pre, **m_pf, **ms_pf})
                        rows.append({**base, 'eps': e, 'method': 'local_lr_ms', **m_lr, **ms_lr})
                        for tag, pb in (('decide_post', prob_post), ('decide_pre', prob_pre)):
                            rows.append({**base, 'eps': e, 'method': tag, 'shared': bool(pb >= 0.5),
                                         **(m_pf if pb >= 0.5 else m_lr)})
                        if a.save_preds and e == 1.0 and base['budget_label'] == '64':
                            SAVED.append(dict(center=int(c), rep=r, idx=te[c].tolist(),
                                              pf=P_pf.argmax(1).tolist(), lr=P_lr.argmax(1).tolist()))
                    # scalar baselines (LW covariance classifier)
                    S_lw = covs['lw']
                    eb, iv, orc_s, orc_sp, sim = [], [], [], [], []
                    evp, Up = eigs['pool']
                    for k in range(K):
                        nt = peer[k, dd]
                        usable = V == 0 or nt > 3 * math.sqrt(V)
                        if counts[k] == 0:
                            p0 = peer[k, :dd] / nt if usable else None
                            for L_ in (eb, iv, orc_s, orc_sp, sim):
                                L_.append(p0)
                            continue
                        eb.append(fuse_class(mloc[k], int(counts[k]), peer[k, :dd], nt, V)[0])
                        if usable and counts[k] >= 2:
                            p = peer[k, :dd] / nt
                            vL = max(1 - mu2[k], 1e-6) / (counts[k] - 1)
                            vP = max(1 - float(p @ p), 1e-6) / nt
                            vD = V * (dd + 1) / nt ** 2
                            iv.append(mloc[k] + vL / (vL + vP + vD) * (p - mloc[k]))
                        else:
                            iv.append(mloc[k] if not usable else peer[k, :dd] / nt)
                        # oracle ceilings (use test means; not feasible)
                        if k in mu_test and usable:
                            muT = mu_test[k]
                            muP = peer_clean[k, :dd] / peer_clean[k, dd]
                            p = peer[k, :dd] / nt
                            vL = max(1 - float(muT @ muT), 1e-6) / counts[k]
                            vP = max(1 - float(muP @ muP), 1e-6) / peer_clean[k, dd]
                            vD = V * (dd + 1) / peer_clean[k, dd] ** 2
                            b2 = float((muP - muT) @ (muP - muT))
                            w = float(oracle_weight(vL, vP + vD + b2))
                            orc_s.append(mloc[k] + w * (p - mloc[k]))
                            beta2 = (Up.T @ (muP - muT)) ** 2
                            lamp = np.maximum(evp, 1e-12)
                            wi = oracle_weight(lamp / counts[k], lamp / peer_clean[k, dd] + V / peer_clean[k, dd] ** 2
                                               + beta2)
                            orc_sp.append(mloc[k] + Up @ (wi * (Up.T @ (p - mloc[k]))))
                        else:
                            orc_s.append(mloc[k]); orc_sp.append(mloc[k])
                        # per-peer similarity weighting
                        if counts[k] >= 2:
                            vL = max(1 - mu2[k], 1e-6) / (counts[k] - 1)
                            num, den = mloc[k] / vL, 1.0 / vL
                            for j in peers:
                                Nj = pk[j][k, dd]
                                if sigma > 0 and Nj <= 3 * sigma:
                                    continue
                                if Nj <= 0:
                                    continue
                                pj = pk[j][k, :dd] / Nj
                                vPj = max(1 - float(pj @ pj), 1e-6) / Nj
                                vDj = sigma ** 2 * (dd + 1) / Nj ** 2
                                gj = float((mloc[k] - pj) @ (mloc[k] - pj))
                                cj = vPj + vDj + max(0.0, gj - vL - vPj - vDj)
                                num += pj / cj; den += 1.0 / cj
                            sim.append(num / den)
                        else:
                            sim.append(mloc[k])
                    for nm, pl in (('scalar_eb', eb), ('inverse_var', iv), ('oracle_scalar', orc_s),
                                   ('oracle_spectral', orc_sp), ('peer_sim', sim)):
                        cov_use = covs['pool'] if nm == 'oracle_spectral' else S_lw
                        rows.append({**base, 'eps': e, 'method': nm, **metr(yte, LDA(pl, cov_use, counts).proba(xte))})
                    gl = [glob[k, :dd] / glob[k, dd] if (sigma == 0 or glob[k, dd] > 3 * sigma * math.sqrt(len(pk)))
                          else None for k in range(K)]
                    rows.append({**base, 'eps': e, 'method': 'dp_global_lda', **metr(yte, LDA(gl, S_lw, counts).proba(xte))})
        print(f'rep {r} rows={len(rows)} {time.time() - t0:.0f}s', flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    if SAVED:
        out.with_name(out.stem + '_preds.json').write_text(json.dumps(SAVED))
    out.with_name(out.stem + '_config.json').write_text(json.dumps({**vars(a), 'meta': meta}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--features', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--eps', nargs='+', default=['0.25', '0.5', '1', '2', '4', '8', 'inf'])
    ap.add_argument('--budgets', nargs='+', default=['16', '32', '64', '128', '256', 'all'])
    ap.add_argument('--reps', type=int, default=20)
    ap.add_argument('--dev', action='store_true')
    ap.add_argument('--frozen', default=None)
    ap.add_argument('--pos-class', type=int, default=0)
    ap.add_argument('--save-preds', action='store_true')
    run(ap.parse_args())
