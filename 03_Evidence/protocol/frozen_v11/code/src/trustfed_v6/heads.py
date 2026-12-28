"""Discriminative heads used in the v6 extension analyses (Deviation 4).

* anchored_lr: class-balanced multinomial logistic regression whose ridge penalty is centred on a prior
  coefficient vector theta0 = [W0, b0] instead of 0 (MAP under a Gaussian prior centred on theta0).
  With theta0 = 0 this is the ordinary ridge-LR objective (intercept also penalised here).
* dp_fedavg: full-batch federated gradient descent on a linear softmax head with record-level Gaussian
  noise on each site's gradient sum, composed over T rounds in zCDP.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp


def _augment(x):
    return np.hstack([x, np.ones((len(x), 1))])


def balanced_weights(y, K):
    counts = np.bincount(y, minlength=K).astype(float)
    present = counts > 0
    w = np.zeros(K)
    w[present] = len(y) / (present.sum() * counts[present])
    return w[y]


def anchored_lr(x, y, K, theta0, C=1.0, maxiter=500):
    """Return theta = [W | b] (K x (d+1)) minimising C sum_i w_i CE_i + 1/2 ||theta - theta0||^2."""
    xa = _augment(x)
    sw = balanced_weights(y, K)
    Y = np.eye(K)[y]
    shape = (K, xa.shape[1])

    def f(flat):
        th = flat.reshape(shape)
        L = xa @ th.T
        lse = logsumexp(L, axis=1)
        P = np.exp(L - lse[:, None])
        loss = C * float(np.sum(sw * (lse - L[np.arange(len(y)), y]))) + 0.5 * float(np.sum((th - theta0) ** 2))
        grad = C * ((P - Y) * sw[:, None]).T @ xa + (th - theta0)
        return loss, grad.ravel()

    res = minimize(f, theta0.ravel().copy(), jac=True, method='L-BFGS-B', options={'maxiter': maxiter})
    return res.x.reshape(shape)


def proba(theta, x):
    L = _augment(x) @ theta.T
    L -= L.max(1, keepdims=True)
    E = np.exp(L)
    return E / E.sum(1, keepdims=True)


def lda_theta(clf):
    """Coefficients of a PrototypeLDA as a linear softmax head; -inf biases are capped at -50."""
    b = np.where(np.isfinite(clf.b), clf.b, -50.0)
    return np.hstack([clf.A, b[:, None]])


def zcdp_rho(epsilon, delta):
    """Largest rho with rho + 2 sqrt(rho log(1/delta)) <= epsilon (Bun & Steinke 2016, Prop. 1.3)."""
    L = math.log(1 / delta)
    return (math.sqrt(L + epsilon) - math.sqrt(L)) ** 2


def dp_fedavg(sites, K, epsilon, delta, T, lr, rng, ridge=1e-3):
    """sites: list of (x, y). Returns global theta after T rounds.

    Per-record gradient of CE w.r.t. theta has Frobenius norm <= ||p - e_y|| * ||(x,1)|| <= 2 (unit x),
    so each site's gradient SUM has add/remove sensitivity 2. Noise std 2 z with
    z = sqrt(T / (2 rho)), giving rho-zCDP per site over T rounds. Site sizes are treated as public.
    """
    d = sites[0][0].shape[1]
    theta = np.zeros((K, d + 1))
    if math.isinf(epsilon):
        z = 0.0
    else:
        z = math.sqrt(T / (2 * zcdp_rho(epsilon, delta)))
    data = [(_augment(x), np.eye(K)[y]) for x, y in sites]
    N = sum(len(xa) for xa, _ in data)
    for _ in range(T):
        G = np.zeros_like(theta)
        for xa, Y in data:
            L = xa @ theta.T
            P = np.exp(L - logsumexp(L, axis=1)[:, None])
            g = (P - Y).T @ xa
            if z > 0:
                g = g + rng.normal(0.0, 2.0 * z, g.shape)
            G += g
        theta = theta - lr * (G / N + ridge * theta)
    return theta
