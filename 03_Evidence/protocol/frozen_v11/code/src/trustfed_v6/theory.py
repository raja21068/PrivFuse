"""v7 theory utilities: oracle/feasible direction-wise risks, dependence-corrected offset fusion,
feasible-weight excess risk, and exact moments of the truncated noisy-ratio estimator.

Notation (one class k, one orthonormal basis U = [u_1..u_d] that is fixed / independent of the errors):
  a_i = u_i' Cov(local mean error) u_i            (= lambda_i / n_k with a common covariance)
  c_i = u_i' Cov(peer error) u_i + V/N^2 + beta_i^2 (peer sampling + DP noise + squared shift)
  C_i = u_i' Cov(local error, peer error) u_i      (0 without offset correction)
For W = diag(w) in U the risk separates: R_i(w) = (1-w)^2 a_i + w^2 c_i + 2 w (1-w) C_i.
"""
from __future__ import annotations

import math

import numpy as np
from scipy import integrate
from scipy.stats import norm


def direction_risk(w, a, c, C=0.0):
    """Expected squared error along one direction for weight w on the peer estimate."""
    return (1 - w) ** 2 * a + w ** 2 * c + 2 * w * (1 - w) * C


def oracle_weight(a, c, C=0.0):
    """Minimiser of direction_risk: (a - C)/(a + c - 2C), clipped to [0, 1]."""
    den = a + c - 2 * C
    return np.clip(np.where(den > 0, (a - C) / np.where(den > 0, den, 1.0), 0.0), 0.0, 1.0)


def oracle_risk(a, c, C=0.0):
    w = oracle_weight(a, c, C)
    return direction_risk(w, a, c, C)


def excess_risk(w_hat, a, c, C=0.0):
    """Exact excess risk of fixed (error-independent) weights: (a + c - 2C)(w_hat - w*)^2 (unclipped w*)."""
    den = a + c - 2 * C
    w_star = (a - C) / den
    return den * (w_hat - w_star) ** 2


def excess_bound(a, c, C, delta_x, delta_y):
    """Bound of Proposition 5: if the plug-in uses x_hat = (a-C)(1+delta_x), y_hat = (c-C)(1+delta_y),
    excess <= 1/4 * R* * (delta_x - delta_y)^2 / (1 + min(delta_x, delta_y))^2."""
    r_star = oracle_risk(a, c, C)
    return 0.25 * r_star * (delta_x - delta_y) ** 2 / (1 + np.minimum(delta_x, delta_y)) ** 2


def offset_corrected_components(lam_loc, lam_peer, n, N, V, pi, n_obs, N_obs, k):
    """Variance components for class k after common-mode correction a_hat = sum_j pi_j (m_j - p_j).

    lam_loc, lam_peer: (d,) diagonal of target / peer within-class covariance in basis U
    n, N: (K,) local and peer counts; pi: (K,) local class proportions over the observed set
    n_obs = sum_j n_j over observed classes; N_obs unused (kept for clarity)
    Returns a (local error var), B (corrected-peer error var w/o residual shift), C (covariance).
    """
    a = lam_loc / n[k]
    peer_var = lambda j: lam_peer / N[j] + V / N[j] ** 2
    B = (1 - pi[k]) ** 2 * peer_var(k)
    for j in range(len(n)):
        if j != k and pi[j] > 0:
            B = B + pi[j] ** 2 * peer_var(j)
    B = B + lam_loc / n_obs          # sum_j pi_j^2 lam/n_j = lam / n_obs
    C = lam_loc / n_obs               # pi_k * lam / n_k
    return a, B, C


# ---------------------------------------------------------------- conditional (implemented) risk
def selection_scalars(N, V, tau):
    """Scalars of the selection event E = {N + z > tau}, z ~ N(0, V):
    P(E), h = E[z/(N+z) | E], q0 = E[1/(N+z)^2 | E], q2 = E[z^2/(N+z)^2 | E]."""
    s = math.sqrt(V)
    lo = (tau - N) / s
    p = norm.sf(lo)
    hi = max(lo + 1e-9, 40.0)
    f = lambda g: integrate.quad(lambda t: g(s * t) * norm.pdf(t), lo, hi, limit=200)[0] / p
    return dict(p=float(p), h=f(lambda z: z / (N + z)), q0=f(lambda z: 1.0 / (N + z) ** 2),
                q2=f(lambda z: z * z / (N + z) ** 2))


def conditional_peer_risk(N, V, tau, d, v_p, mu_p, b):
    """Exact E[ ||p~ - mu||^2 | E ] for p~ = (S+Z)/(N+z), S/N = mu_p + xi_P (mean 0, E||xi_P||^2 = v_p),
    b = mu_p - mu (shift); Z ~ N(0, V I_d), z ~ N(0, V), all independent; E depends on z only.
    = v_p (1 - 2h) + ||b||^2 + V d q0 + (||mu_p||^2 + v_p) q2 - 2 h b'mu_p."""
    sc = selection_scalars(N, V, tau)
    mu_p, b = np.asarray(mu_p, float), np.asarray(b, float)
    return (v_p * (1 - 2 * sc['h']) + float(b @ b) + V * d * sc['q0']
            + (float(mu_p @ mu_p) + v_p) * sc['q2'] - 2 * sc['h'] * float(b @ mu_p))


# ---------------------------------------------------------------- truncated noisy ratio
def truncated_ratio_moments(N, V, d, m2, tau):
    """Exact conditional moments of eta = S~/N~ - S/N given the release passes N~ > tau.

    eta = (Z - m z)/(N + z), Z ~ N(0, V I_d), z ~ N(0, V) independent, ||m||^2 = m2.
    Returns dict(prob_pass, mse, bias_coef, mse_delta) where E[eta | pass] = bias_coef * m and
    mse = E[||eta||^2 | pass]; mse_delta = V (d + m2)/N^2 (first-order value).
    """
    s = math.sqrt(V)
    lo = (tau - N) / s                # z / s > lo  <=>  N + z > tau
    p = norm.sf(lo)
    if p <= 0:
        return dict(prob_pass=0.0, mse=np.nan, bias_coef=np.nan, mse_delta=V * (d + m2) / N ** 2)

    def f_mse(t):
        z = s * t
        return (V * d + m2 * z * z) / (N + z) ** 2 * norm.pdf(t)

    def f_bias(t):
        z = s * t
        return -z / (N + z) * norm.pdf(t)

    hi = max(lo + 1e-9, 40.0)
    mse = integrate.quad(f_mse, lo, hi, limit=200)[0] / p
    bias = integrate.quad(f_bias, lo, hi, limit=200)[0] / p
    return dict(prob_pass=float(p), mse=float(mse), bias_coef=float(bias), mse_delta=V * (d + m2) / N ** 2)
