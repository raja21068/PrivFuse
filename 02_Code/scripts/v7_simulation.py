"""v7 factorial simulation (plan item S): oracle vs feasible fusion under controlled anisotropy, shift
alignment, peer-covariance misalignment, sample sizes and privacy noise.

Outputs results/v7/sim/sim.csv (one row per cell x estimator: mean relative Euclidean and Mahalanobis risk vs
the local mean) and offset.csv (common-mode experiment with/without dependence correction).
"""
import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.covariance import LedoitWolf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trustfed_v6.fusion import analytic_gaussian_sigma, fuse_class_spectral, shared_shift_profile  # noqa: E402
from trustfed_v6.theory import oracle_weight, offset_corrected_components  # noqa: E402

D, K, TR, NPEERS = 32, 8, 0.15, 5


def spectrum(kappa):
    lam = np.geomspace(1.0, 1.0 / kappa, D)
    return lam * TR / lam.sum()


def givens_rotate(U, phi):
    """Rotate pairs (i, d-1-i) of eigenvectors by angle phi: mixes high- and low-variance directions."""
    R = U.copy()
    c, s = math.cos(phi), math.sin(phi)
    for i in range(D // 2):
        j = D - 1 - i
        R[:, i], R[:, j] = c * U[:, i] - s * U[:, j], s * U[:, i] + c * U[:, j]
    return R


def scalar_plugin(m, n, p, Nt, V, trS, aware=True, shift=True):
    vL = trS / n
    vP = trS / Nt
    vDP = V * D / Nt ** 2 if aware else 0.0
    g = float((m - p) @ (m - p))
    b2 = max(0.0, g - vL - vP - vDP) if shift else 0.0
    w = min(1.0, vL / (vL + vP + vDP + b2))
    return m + w * (p - m)


def run_cell(rng, kappa, s, theta, phi, n, N, eps, reps, struct='shared'):
    lam = spectrum(kappa)
    U = np.linalg.qr(rng.normal(size=(D, D)))[0]
    Sig = (U * lam) @ U.T
    Up = givens_rotate(U, phi)
    SigP = (Up * lam) @ Up.T
    Sig_half, SigP_half = U * np.sqrt(lam), Up * np.sqrt(lam)
    Prec = (U / lam) @ U.T
    sigma = 0.0 if math.isinf(eps) else analytic_gaussian_sigma(eps, 1e-5)
    V = NPEERS * sigma ** 2
    base = rng.normal(size=D); base *= 0.9 / np.linalg.norm(base)
    mu = base + 0.12 * rng.normal(size=(K, D)) / math.sqrt(D)
    direction = math.cos(theta) * U[:, 0] + math.sin(theta) * U[:, -1]
    signs = rng.choice([-1.0, 1.0], K)
    if struct == 'shared':
        muP = mu + s * signs[:, None] * direction[None]      # one shift direction shared by classes
    else:                                                    # class-specific random directions
        R = rng.normal(size=(K, D)); R /= np.linalg.norm(R, axis=1, keepdims=True)
        muP = mu + s * R
    bdir = (U.T @ (muP - mu).T).T ** 2                       # beta_i^2 per class
    peer_diag = np.einsum('ij,jk,ki->i', U.T, SigP, U)       # diag(U' SigP U)
    names = ['scalar_dp', 'scalar_nodp', 'inverse_var', 'oracle_scalar', 'spectral_lw', 'spectral_iso',
             'spectral_trueSigma', 'oracle_spectral', 'spectral_lw_own', 'spectral_lw_shared',
             'spectral_iso_shared', 'spectral_trueSigma_shared']
    err = {k: np.zeros(2) for k in names + ['local']}
    for _ in range(reps):
        X = mu[:, None, :] + rng.normal(size=(K, n, D)) @ Sig_half.T
        m = X.mean(1)
        resid = (X - m[:, None, :]).reshape(-1, D)
        lw = LedoitWolf(assume_centered=True).fit(resid) if K * n > 2 else None
        ev, evec = np.linalg.eigh(lw.covariance_)
        trS = float(np.trace(lw.covariance_))
        mP = muP + rng.normal(size=(K, D)) @ SigP_half.T / math.sqrt(N)
        Z = rng.normal(0, math.sqrt(V), (K, D)) if V > 0 else np.zeros((K, D))
        z = rng.normal(0, math.sqrt(V), K) if V > 0 else np.zeros(K)
        Nt = N + z
        p = (N * mP + Z) / Nt[:, None]
        Sk = p * Nt[:, None]
        iso_ev, iso_vec = np.full(D, trS / D), np.eye(D)
        prof = {nm: shared_shift_profile(list(m), [n] * K, list(Sk), list(Nt), V, e_, v_, min_snr=0.0)
                for nm, e_, v_ in (('lw', ev, evec), ('iso', iso_ev, iso_vec), ('true', lam, U))}
        for k in range(K):
            est = {'local': m[k],
                   'scalar_dp': scalar_plugin(m[k], n, p[k], Nt[k], V, trS, True),
                   'scalar_nodp': scalar_plugin(m[k], n, p[k], Nt[k], V, trS, False),
                   'inverse_var': scalar_plugin(m[k], n, p[k], Nt[k], V, trS, True, shift=False)}
            vL, vP, vDP = TR / n, TR / N, V * D / N ** 2
            w = oracle_weight(vL, vP + vDP + float((muP[k] - mu[k]) @ (muP[k] - mu[k])))
            est['oracle_scalar'] = m[k] + w * (p[k] - m[k])
            S_k, Nk = p[k] * Nt[k], Nt[k]
            est['spectral_lw'] = fuse_class_spectral(m[k], n, S_k, Nk, V, ev, evec, min_snr=0.0)[0]
            est['spectral_iso'] = fuse_class_spectral(m[k], n, S_k, Nk, V, np.full(D, trS / D), np.eye(D),
                                                      min_snr=0.0)[0]
            est['spectral_trueSigma'] = fuse_class_spectral(m[k], n, S_k, Nk, V, lam, U, min_snr=0.0)[0]
            est['spectral_lw_own'] = fuse_class_spectral(m[k], n, S_k, Nk, V, ev, evec, min_snr=0.0,
                                                         shift_model='own')[0]
            est['spectral_lw_shared'] = fuse_class_spectral(m[k], n, S_k, Nk, V, ev, evec, min_snr=0.0,
                                                            shift_profile=prof['lw'])[0]
            est['spectral_iso_shared'] = fuse_class_spectral(m[k], n, S_k, Nk, V, iso_ev, iso_vec, min_snr=0.0,
                                                             shift_profile=prof['iso'])[0]
            est['spectral_trueSigma_shared'] = fuse_class_spectral(m[k], n, S_k, Nk, V, lam, U, min_snr=0.0,
                                                                   shift_profile=prof['true'])[0]
            wi = oracle_weight(lam / n, peer_diag / N + V / N ** 2 + bdir[k])
            est['oracle_spectral'] = m[k] + U @ (wi * (U.T @ (p[k] - m[k])))
            for nm, e in est.items():
                dlt = e - mu[k]
                err[nm] += [float(dlt @ dlt), float(dlt @ Prec @ dlt)]
    loc = err['local']
    return {nm: (v / loc).tolist() for nm, v in err.items()}


def offset_experiment(rng, reps=400):
    """Common-mode shift a plus small residuals; compare spectral fusion with offset correction using
    independent-error weights vs dependence-corrected weights (Prop. 4); imbalanced local classes."""
    rows = []
    lam = spectrum(20)
    U = np.linalg.qr(rng.normal(size=(D, D)))[0]
    half = U * np.sqrt(lam)
    for n_major, a_norm, eps in itertools.product([8, 32, 128], [0.0, 0.1, 0.2], [1.0, 4.0]):
        n = np.array([n_major] + [max(2, n_major // 8)] * (K - 1))
        N = np.full(K, 1500.0)
        sigma = analytic_gaussian_sigma(eps, 1e-5)
        V = NPEERS * sigma ** 2
        base = rng.normal(size=D); base *= 0.9 / np.linalg.norm(base)
        mu = base + 0.12 * rng.normal(size=(K, D)) / math.sqrt(D)
        a = rng.normal(size=D); a *= a_norm / np.linalg.norm(a)
        r = 0.02 * rng.normal(size=(K, D)) / math.sqrt(D)
        muP = mu - a[None] - r
        pi = n / n.sum()
        acc = {'local': 0.0, 'spectral_noOC': 0.0, 'oc_indep': 0.0, 'oc_dc': 0.0}
        for _ in range(reps):
            m = np.stack([mu[k] + (rng.normal(size=(n[k], D)) @ half.T).mean(0) for k in range(K)])
            mP = muP + rng.normal(size=(K, D)) @ half.T / np.sqrt(N)[:, None]
            Z = rng.normal(0, math.sqrt(V), (K, D)); z = rng.normal(0, math.sqrt(V), K)
            Nt = N + z
            p = (N[:, None] * mP + Z) / Nt[:, None]
            a_hat = pi @ m - pi @ p
            pc = p + a_hat
            for k in range(K):
                acc['local'] += float(((m[k] - mu[k]) ** 2).sum())
                f = fuse_class_spectral(m[k], int(n[k]), p[k] * Nt[k], Nt[k], V, lam, U, min_snr=0.0)[0]
                acc['spectral_noOC'] += float(((f - mu[k]) ** 2).sum())
                f = fuse_class_spectral(m[k], int(n[k]), pc[k] * Nt[k], Nt[k], V, lam, U, min_snr=0.0)[0]
                acc['oc_indep'] += float(((f - mu[k]) ** 2).sum())
                A, Bv, C = offset_corrected_components(lam, lam, n.astype(float), Nt, V, pi, n.sum(), None, k)
                gap = U.T @ (m[k] - pc[k])
                excess = max(0.0, float(gap @ gap) - float(np.sum(A + Bv - 2 * C)))
                Bt = Bv + excess * lam / lam.sum()
                w = oracle_weight(A, Bt, C)
                f = m[k] + U @ (w * (U.T @ (pc[k] - m[k])))
                acc['oc_dc'] += float(((f - mu[k]) ** 2).sum())
        for nm, v in acc.items():
            rows.append(dict(n_major=n_major, common_shift=a_norm, eps=eps, method=nm,
                             rel_risk=v / acc['local']))
    return pd.DataFrame(rows)


def main(out='../04_Outputs/results/v7/sim', reps=300, shard=0, nshards=1):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    target = out / f'sim_shard{shard}.csv'
    if target.exists():
        raise SystemExit('refusing to overwrite')
    grid = list(itertools.product([1, 5, 20, 100], [0.0, 0.05, 0.1, 0.2], [0, 45, 90], [0, 45],
                                  [4, 16, 64], [200, 2000], [1.0, 4.0, float('inf')]))
    grid = [g + ('shared',) for g in grid] + [g + ('random',) for g in grid if g[2] == 0]
    rows = []
    for i, (kappa, s, th, ph, n, N, eps, st) in enumerate(grid):
        if i % nshards != shard:
            continue
        rng = np.random.default_rng([20261013, i])   # per-cell seed: results independent of sharding
        res = run_cell(rng, kappa, s, math.radians(th), math.radians(ph), n, N, eps, reps, st)
        for nm, (re, rm) in res.items():
            rows.append(dict(kappa=kappa, shift=s, theta=th, phi=ph, n=n, N=N, eps=eps, struct=st, method=nm,
                             rel_risk=re, rel_risk_mahal=rm))
        if i % 50 == 0:
            print(i, len(grid), flush=True)
    pd.DataFrame(rows).to_csv(target, index=False)
    if shard == 0:
        offset_experiment(np.random.default_rng(777)).to_csv(out / 'offset.csv', index=False)
    (out / 'config.json').write_text(json.dumps(dict(D=D, K=K, trace=TR, peers=NPEERS, reps=reps, seed=20261013)))


if __name__ == '__main__':
    main(reps=int(sys.argv[1]), shard=int(sys.argv[2]), nshards=int(sys.argv[3]))
