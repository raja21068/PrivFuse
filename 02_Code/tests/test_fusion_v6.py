import math

import numpy as np
import pytest
from scipy.stats import norm

from trustfed_v6.fusion import (SENSITIVITY, analytic_gaussian_sigma, dp_variance, fuse_class,
                                local_mean_variance, release_packet, class_log_prior, PrototypeLDA)


def unit(rng, n, d, mu):
    x = mu + rng.normal(size=(n, d)) * 0.3
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_analytic_gaussian_meets_delta_and_is_tight():
    for eps in (0.5, 1.0, 4.0):
        s = analytic_gaussian_sigma(eps, 1e-5)
        a, b = SENSITIVITY / (2 * s), eps * s / SENSITIVITY
        d = norm.cdf(a - b) - math.exp(eps) * norm.cdf(-a - b)
        assert d <= 1e-5 + 1e-12
        s2 = s * 0.99
        a, b = SENSITIVITY / (2 * s2), eps * s2 / SENSITIVITY
        assert norm.cdf(a - b) - math.exp(eps) * norm.cdf(-a - b) > 1e-5


def test_analytic_sigma_not_larger_than_classical_bound():
    eps, delta = 0.8, 1e-5
    classical = SENSITIVITY * math.sqrt(2 * math.log(1.25 / delta)) / eps
    assert analytic_gaussian_sigma(eps, delta) < classical


def test_local_mean_variance_unbiased_on_sphere():
    rng = np.random.default_rng(0)
    d, n = 16, 8
    mu_dir = np.zeros(d); mu_dir[0] = 1.0
    pop = unit(rng, 200000, d, mu_dir)
    mu = pop.mean(0)
    errs, ests = [], []
    for _ in range(4000):
        s = pop[rng.integers(0, len(pop), n)]
        m = s.mean(0)
        errs.append(((m - mu) ** 2).sum()); ests.append(local_mean_variance(m, n))
    assert abs(np.mean(ests) - np.mean(errs)) / np.mean(errs) < 0.05


def test_dp_variance_formula_matches_simulation():
    rng = np.random.default_rng(1)
    d, n, sigma = 32, 400, 3.0
    mu_dir = np.zeros(d); mu_dir[1] = 1.0
    x = unit(rng, n, d, mu_dir)
    y = np.zeros(n, int)
    m = x.mean(0)
    errs = []
    for _ in range(3000):
        pk = release_packet(x, y, 1, sigma, rng)
        errs.append(((pk[0, :d] / pk[0, d] - m) ** 2).sum())
    pred = dp_variance(sigma ** 2, d, n)
    assert abs(np.mean(errs) - pred) / pred < 0.08


def test_release_packet_requires_unit_norm():
    with pytest.raises(ValueError):
        release_packet(np.ones((3, 4)), np.zeros(3, int), 1, 1.0, np.random.default_rng(0))


def test_fusion_weight_limits():
    rng = np.random.default_rng(2)
    d = 64
    mu = np.zeros(d); mu[0] = 1.0
    x = unit(rng, 5000, d, mu)
    peer_sum, peer_n = x.sum(0), float(len(x))
    # no noise, no shift, tiny local n -> weight close to 1 on average (plug-in
    # weights concentrate only in higher dimension, James-Stein regime)
    ws = [fuse_class(x[rng.integers(0, 5000, 3)].mean(0), 3, peer_sum, peer_n, 0.0)[1].weight
          for _ in range(200)]
    assert np.mean(ws) > 0.8
    # huge DP noise -> peer unusable or weight ~0
    proto, diag = fuse_class(x[:3].mean(0), 3, peer_sum, peer_n, V=1e9)
    assert (not diag.usable) or diag.weight < 0.05
    # strong shift -> small weight
    shifted = -x
    m_big = x[:2000].mean(0)
    _, diag = fuse_class(m_big, 2000, shifted.sum(0), peer_n, 0.0)
    assert diag.weight < 0.01


def test_missing_local_class_uses_peer():
    p, diag = fuse_class(None, 0, np.ones(4) * 100.0, 200.0, 1.0)
    assert diag.weight == 1.0 and p is not None


def test_prior_and_lda_shapes():
    rng = np.random.default_rng(3)
    d, K = 6, 3
    x = unit(rng, 60, d, np.eye(d)[0])
    y = rng.integers(0, 2, 60)
    lp = class_log_prior(np.bincount(y, minlength=K))
    assert np.isclose(np.exp(lp).sum(), 1.0) and lp[2] < lp[0]
    means = {k: x[y == k].mean(0) for k in range(2)}
    clf = PrototypeLDA([means[0], means[1], None], x, y, means, lp)
    assert clf.scores(x).shape == (60, K) and (clf.predict(x) != 2).all()


def test_spectral_fusion_trusts_peer_in_high_variance_directions_only():
    from trustfed_v6.fusion import fuse_class_spectral
    d = 4
    evals = np.array([1e-4, 1e-3, 1e-2, 1e-1])
    evecs = np.eye(d)
    m = np.zeros(d)
    p = np.full(d, 0.01)
    n_peer, V = 1000.0, 4.0  # V/n^2 = 4e-6 per direction
    proto, _ = fuse_class_spectral(m, 5, p * n_peer, n_peer, V, evals, evecs)
    w = proto / p                      # per-direction weight on the peer mean
    assert np.all(np.diff(w) > 0)      # more weight where local sampling noise is larger
    assert 0 <= w.min() and w.max() <= 1


def test_spectral_without_dp_variance_differs_when_noise_dominates():
    from trustfed_v6.fusion import fuse_class_spectral
    rng = np.random.default_rng(5)
    d = 32
    evals = np.linspace(1e-4, 2e-2, d)
    evecs = np.linalg.qr(rng.normal(size=(d, d)))[0]
    m = rng.normal(size=d) * 0.01
    s = (m + rng.normal(size=d) * 0.05) * 200.0
    a, _ = fuse_class_spectral(m, 10, s, 200.0, 100.0, evals, evecs, dp_aware=True)
    b, _ = fuse_class_spectral(m, 10, s, 200.0, 100.0, evals, evecs, dp_aware=False)
    assert not np.allclose(a, b)


def test_offset_correction_recovers_common_mode_shift():
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        'runner', Path(__file__).resolve().parents[1] / 'scripts' / 'v6_run_experiments.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    K, d = runner.K, 6
    rng = np.random.default_rng(4)
    peer_means = rng.normal(size=(K, d))
    shift = rng.normal(size=d)
    counts = np.array([5, 3, 0, 4, 0, 0, 2, 0])
    xl = np.vstack([np.repeat((peer_means[k] + shift)[None], counts[k], 0) for k in range(K)])
    yl = np.concatenate([np.full(counts[k], k) for k in range(K)])
    peer = np.hstack([peer_means * 100.0, np.full((K, 1), 100.0)])
    out, ok = runner.offset_corrected(peer, xl, yl, counts, 0.0, d)
    assert ok.all()
    np.testing.assert_allclose(out[:, :d] / out[:, d:], peer_means + shift, atol=1e-10)


def test_anchored_lr_matches_sklearn_when_anchor_zero_and_all_classes_present():
    from sklearn.linear_model import LogisticRegression
    from trustfed_v6.heads import anchored_lr, proba
    rng = np.random.default_rng(7)
    K, d = 3, 5
    x = unit(rng, 300, d, np.eye(d)[0]) + 0
    y = rng.integers(0, K, 300)
    x[y == 1, 1] += 0.5
    x = x / np.linalg.norm(x, axis=1, keepdims=True)
    th = anchored_lr(x, y, K, np.zeros((K, d + 1)))
    sk = LogisticRegression(C=1.0, class_weight='balanced', max_iter=5000).fit(x, y)
    agree = np.mean(proba(th, x).argmax(1) == sk.predict(x))
    assert agree > 0.97  # differs only by the (here penalised) intercept


def test_anchored_lr_stays_at_anchor_without_data_influence():
    from trustfed_v6.heads import anchored_lr
    rng = np.random.default_rng(8)
    K, d = 3, 4
    x = unit(rng, 20, d, np.eye(d)[0]); y = rng.integers(0, K, 20)
    th0 = rng.normal(size=(K, d + 1))
    th = anchored_lr(x, y, K, th0, C=1e-8)
    np.testing.assert_allclose(th, th0, atol=1e-5)


def test_zcdp_rho_inverts_conversion():
    from trustfed_v6.heads import zcdp_rho
    for eps in (0.5, 1, 4):
        r = zcdp_rho(eps, 1e-5)
        assert abs(r + 2 * math.sqrt(r * math.log(1e5)) - eps) < 1e-9


def test_theory_excess_identity_and_bound():
    from trustfed_v6.theory import direction_risk, oracle_weight, excess_risk, excess_bound, oracle_risk
    rng = np.random.default_rng(11)
    for _ in range(200):
        a, c = rng.uniform(1e-4, 1e-2, 2)
        C = rng.uniform(0, 0.9) * min(a, c)
        w_star = (a - C) / (a + c - 2 * C)
        dx, dy = rng.uniform(-0.6, 1.5, 2)
        x_hat, y_hat = (a - C) * (1 + dx), (c - C) * (1 + dy)
        w_hat = x_hat / (x_hat + y_hat)
        ex = direction_risk(w_hat, a, c, C) - direction_risk(w_star, a, c, C)
        assert abs(ex - excess_risk(w_hat, a, c, C)) < 1e-12
        assert ex <= excess_bound(a, c, C, dx, dy) + 1e-12


def test_offset_correction_covariance_by_simulation():
    from trustfed_v6.theory import offset_corrected_components
    rng = np.random.default_rng(12)
    K, d = 3, 2
    lam = np.array([0.02, 0.005]); n = np.array([10, 5, 20]); N = np.array([300, 200, 400]); V = 4.0
    pi = n / n.sum()
    k = 0
    a, B, C = offset_corrected_components(lam, lam, n, N, V, pi, n.sum(), N.sum(), k)
    eL, eP = [], []
    for _ in range(40000):
        xl = [rng.normal(0, np.sqrt(lam / n[j])) for j in range(K)]
        xp = [rng.normal(0, np.sqrt(lam / N[j] + V / N[j] ** 2)) for j in range(K)]
        a_hat = sum(pi[j] * (xl[j] - xp[j]) for j in range(K))
        eL.append(xl[k]); eP.append(xp[k] + a_hat)
    eL, eP = np.array(eL), np.array(eP)
    np.testing.assert_allclose(eP.var(0), B, rtol=0.05)
    np.testing.assert_allclose((eL * eP).mean(0), C, rtol=0.08)


def test_truncated_ratio_matches_monte_carlo():
    from trustfed_v6.theory import truncated_ratio_moments
    rng = np.random.default_rng(13)
    N, V, d, m = 60.0, 100.0, 8, np.r_[0.9, np.zeros(7)]
    tau = 3 * np.sqrt(V)
    res = truncated_ratio_moments(N, V, d, float(m @ m), tau)
    Z = rng.normal(0, np.sqrt(V), (400000, d)); z = rng.normal(0, np.sqrt(V), 400000)
    keep = N + z > tau
    eta = (Z[keep] - np.outer(z[keep], m)) / (N + z[keep])[:, None]
    assert abs(keep.mean() - res['prob_pass']) < 0.003
    assert abs((eta ** 2).sum(1).mean() - res['mse']) / res['mse'] < 0.03
    assert abs(eta[:, 0].mean() / 0.9 - res['bias_coef']) < 0.01


def test_excess_bound_needs_nonnegative_covariance():
    from trustfed_v6.theory import direction_risk, excess_bound
    a = c = 1.0; C = -0.9
    w_star = (a - C) / (a + c - 2 * C)
    x_hat, y_hat = (a - C) * 2, (c - C)
    w_hat = x_hat / (x_hat + y_hat)
    ex = direction_risk(w_hat, a, c, C) - direction_risk(w_star, a, c, C)
    assert abs(ex - 0.10556) < 1e-4
    assert ex > excess_bound(a, c, C, 1.0, 0.0)   # bound fails without C >= 0, as stated in the paper


def test_ratio_bias_second_order():
    rng = np.random.default_rng(14)
    N, V, d = 200.0, 400.0, 4
    m = np.array([0.6, 0.3, 0.0, 0.0])
    Z = rng.normal(0, np.sqrt(V), (2_000_000, d)); z = rng.normal(0, np.sqrt(V), 2_000_000)
    keep = N + z > 3 * np.sqrt(V)
    eta = (Z[keep] - np.outer(z[keep], m)) / (N + z[keep])[:, None]
    pred = m * V / N ** 2
    np.testing.assert_allclose(eta.mean(0)[:2], pred[:2], rtol=0.15)


def test_conditional_peer_risk_exact():
    from trustfed_v6.theory import conditional_peer_risk
    rng = np.random.default_rng(15)
    d, N, V = 6, 40.0, 25.0
    tau = 3 * np.sqrt(V)
    mu = rng.normal(size=d) * 0.3
    mu_p = mu + np.r_[0.2, -0.1, 0, 0, 0, 0]
    sd_p = 0.05
    R = 600000
    xi = rng.normal(0, sd_p, (R, d)); Z = rng.normal(0, np.sqrt(V), (R, d)); z = rng.normal(0, np.sqrt(V), R)
    keep = N + z > tau
    m = mu_p + xi[keep]
    p = (N * m + Z[keep]) / (N + z[keep])[:, None]
    mc = np.mean(((p - mu) ** 2).sum(1))
    th = conditional_peer_risk(N, V, tau, d, d * sd_p ** 2, mu_p, mu_p - mu)
    assert abs(mc - th) / th < 0.02


def test_exact_noise_floor_bound_on_conditional_peer_risk():
    """D_k >= V d q0 exactly (feature noise is independent), while the first-order V d / N^2 can exceed D_k."""
    from trustfed_v6.theory import selection_scalars
    rng = np.random.default_rng(11)
    d, V = 8, 30.0
    tau = 3 * np.sqrt(V)
    first_order_violated = False
    for N in (20.0, 40.0, 200.0):
        mu = np.zeros(d); mu[0] = 0.6
        muP = mu.copy(); muP[1] = 0.2
        R = 200000
        SN = muP + rng.standard_normal((R, d)) * np.sqrt(0.05 / N)
        z = rng.standard_normal(R) * np.sqrt(V)
        Z = rng.standard_normal((R, d)) * np.sqrt(V)
        keep = N + z > tau
        p = (SN * N + Z) / (N + z)[:, None]
        Dk = ((p[keep] - mu) ** 2).sum(1).mean()
        q0 = selection_scalars(N, V, tau)['q0']
        assert Dk >= V * d * q0 * 0.99
        first_order_violated |= V * d / N ** 2 > Dk
    assert first_order_violated
