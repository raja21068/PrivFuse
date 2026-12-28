"""Noise-calibrated fusion of local and differentially private peer class prototypes.

Setting (v6). Each site holds unit-norm frozen embeddings. Every site releases ONE
record-level Gaussian-mechanism packet of per-class feature sums and counts. A
target site combines, class by class, its own (non-released) class mean with the
leave-target-out pooled DP peer mean, using a weight derived from an error
decomposition into (i) local sampling error, (ii) peer sampling error, (iii) DP
noise, whose variance is public, and (iv) cross-site shift.

Nothing here is a clinical-safety or population-risk guarantee. The DP statement
covers released packets only; target-site heads and metrics are not protected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm

SENSITIVITY = math.sqrt(2.0)  # one unit-norm record adds (x, 1) to one class slot


# ----------------------------------------------------------------------------
# Privacy: analytic Gaussian mechanism (Balle & Wang, ICML 2018, Theorem 8)
# ----------------------------------------------------------------------------
def analytic_gaussian_sigma(epsilon: float, delta: float, sensitivity: float = SENSITIVITY) -> float:
    """Smallest Gaussian std giving (epsilon, delta)-DP for one release (bisection)."""
    if not (epsilon > 0 and 0 < delta < 1 and sensitivity > 0):
        raise ValueError('invalid privacy parameters')

    def delta_of(sigma):
        a = sensitivity / (2 * sigma)
        b = epsilon * sigma / sensitivity
        return norm.cdf(a - b) - math.exp(epsilon) * norm.cdf(-a - b)

    lo, hi = 1e-6, 1.0
    while delta_of(hi) > delta:
        hi *= 2
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if delta_of(mid) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def release_packet(x: np.ndarray, y: np.ndarray, classes: int, sigma: float,
                   rng: np.random.Generator) -> np.ndarray:
    """Return a (K, d+1) noisy [sum, count] packet. Record-level add/remove adjacency.

    `rng` must be a cryptographically secure source in deployment; the experiments
    use a seeded numpy generator so that simulations are reproducible.
    """
    x = np.asarray(x, float)
    if not np.allclose(np.linalg.norm(x, axis=1), 1.0, atol=1e-5):
        raise ValueError('features must be unit norm (sensitivity sqrt(2) relies on it)')
    d = x.shape[1]
    packet = np.zeros((classes, d + 1))
    np.add.at(packet[:, :d], y, x)
    packet[:, d] = np.bincount(y, minlength=classes)
    if sigma > 0:
        packet = packet + rng.normal(0.0, sigma, packet.shape)
    return packet


# ----------------------------------------------------------------------------
# Error decomposition and fusion
# ----------------------------------------------------------------------------
@dataclass
class ClassFusion:
    weight: float            # weight on the peer prototype
    v_local: float           # estimated E||m - mu||^2
    v_dp: float              # DP-noise contribution to E||p - m_peer||^2 (public)
    v_peer: float            # estimated peer sampling variance
    shift2: float            # estimated ||mu_peer - mu_target||^2 (>=0)
    forecast_gain: float     # predicted reduction of prototype MSE vs local mean
    usable: bool             # peer denominator significantly above noise


def local_mean_variance(m: np.ndarray, n: int) -> float:
    """Unbiased E||m - mu||^2 for unit-norm data: (1 - ||m||^2)/(n - 1).

    Because ||x|| = 1, tr Cov(x) = 1 - ||mu||^2 and E||m||^2 = ||mu||^2 + tr/n.
    """
    if n < 2:
        return math.inf
    return max(0.0, 1.0 - float(m @ m)) / (n - 1)


def dp_variance(V: float, d: int, n_tilde: float) -> float:
    """Delta-method E||S~/n~ - S/n||^2 ~= V (d + ||m||^2) / n^2 <= V (d+1)/n^2."""
    return V * (d + 1) / n_tilde ** 2


def fuse_class(m_local: np.ndarray | None, n_local: int, s_peer: np.ndarray,
               n_peer_tilde: float, V: float, *, min_snr: float = 3.0,
               dp_aware: bool = True) -> tuple[np.ndarray | None, ClassFusion]:
    """Fuse one class. Returns (prototype or None if class unusable, diagnostics).

    dp_aware=False reproduces a non-private shrinkage rule (Grimberg et al. 2021
    style) that treats the noisy peer mean as an ordinary sample mean of size n~.
    """
    d = s_peer.shape[0]
    usable = V == 0 or n_peer_tilde > min_snr * math.sqrt(V)
    if not usable:
        if m_local is None or n_local < 1:
            return None, ClassFusion(0.0, math.inf, math.inf, math.inf, math.nan, 0.0, False)
        return m_local, ClassFusion(0.0, local_mean_variance(m_local, n_local), math.inf,
                                    math.inf, math.nan, 0.0, False)
    p = s_peer / n_peer_tilde
    v_dp = dp_variance(V, d, n_peer_tilde) if dp_aware else 0.0
    # peer sampling variance; E||p||^2 is inflated by v_dp so add it back
    v_peer = max(0.0, 1.0 - float(p @ p) + v_dp) / max(n_peer_tilde, 1.0)
    if m_local is None or n_local < 2:
        # nothing (or a single point) locally: local variance unestimable, use peer (w = 1)
        return p, ClassFusion(1.0, math.inf, v_dp, v_peer, math.nan, math.inf, True)
    v_loc = local_mean_variance(m_local, n_local)
    gap2 = float((m_local - p) @ (m_local - p))
    shift2 = max(0.0, gap2 - v_loc - v_peer - v_dp)
    denom = v_loc + v_peer + v_dp + shift2
    w = 0.0 if denom <= 0 else min(1.0, v_loc / denom)
    proto = (1 - w) * m_local + w * p
    gain = v_loc - ((1 - w) ** 2 * v_loc + w ** 2 * (v_peer + v_dp + shift2))
    return proto, ClassFusion(w, v_loc, v_dp, v_peer, shift2, gain, True)


def fuse_class_spectral(m_local: np.ndarray | None, n_local: int, s_peer: np.ndarray,
                        n_peer_tilde: float, V: float, evals: np.ndarray, evecs: np.ndarray,
                        *, min_snr: float = 3.0, shift_model: str = 'prop',
                        dp_aware: bool = True, shift_profile: np.ndarray | None = None
                        ) -> tuple[np.ndarray | None, ClassFusion]:
    """Direction-wise fusion in the eigenbasis of the target's within-class covariance.

    Sampling error of a class mean is anisotropic (variance lambda_i / n along
    eigenvector u_i), whereas Gaussian-mechanism noise is isotropic (V / n~^2 in every
    direction). The weight on the peer mean along u_i is
        w_i = (lambda_i/n) / (lambda_i/n + lambda_i/n~ + V/n~^2 + b_i^2),
    with the total shift b^2 estimated from the Euclidean gap after subtracting the
    *known* DP variance, and distributed over directions either proportionally to
    lambda_i ('prop') or uniformly ('iso'). Without the public DP variance
    (dp_aware=False) the noise is indistinguishable from shift and is distributed by
    the shift model instead, which is the ablation.
    """
    d = s_peer.shape[0]
    usable = V == 0 or n_peer_tilde > min_snr * math.sqrt(V)
    if not usable or m_local is None or n_local < 1:
        return fuse_class(m_local, n_local, s_peer, n_peer_tilde, V, min_snr=min_snr, dp_aware=dp_aware)
    # local sampling variance uses the POOLED within-class spectrum, so it is defined for n = 1
    p = s_peer / n_peer_tilde
    lam = np.maximum(evals, 1e-12)
    v_dp_dir = V / n_peer_tilde ** 2                     # per direction (isotropic)
    v_dp_tot = v_dp_dir * d
    v_loc_dir = lam / n_local
    v_peer_dir = lam / n_peer_tilde
    gap = evecs.T @ (m_local - p)
    excess = float(gap @ gap) - v_loc_dir.sum() - v_peer_dir.sum() - (v_dp_tot if dp_aware else 0.0)
    b2 = max(0.0, excess)
    if shift_model == 'own':
        own = np.maximum(gap ** 2 - v_loc_dir - v_peer_dir - (v_dp_dir if dp_aware else 0.0), 0.0)
        shift_profile = own if own.sum() > 0 else None
    if shift_profile is not None and np.sum(shift_profile) > 0:
        share = np.asarray(shift_profile, float) / np.sum(shift_profile)
    else:
        share = lam / lam.sum() if shift_model in ('prop', 'own', 'shared') else np.full(d, 1.0 / d)
    b2_dir = b2 * share
    noise_dir = v_peer_dir + b2_dir + (v_dp_dir if dp_aware else 0.0)
    w = np.clip(v_loc_dir / (v_loc_dir + noise_dir), 0.0, 1.0)
    proto = m_local - evecs @ (w * gap)                  # = m + w (p - m) per direction
    gain = float(np.sum(v_loc_dir - ((1 - w) ** 2 * v_loc_dir
                                     + w ** 2 * (v_peer_dir + b2_dir + v_dp_dir))))
    return proto, ClassFusion(float(np.mean(w)), float(v_loc_dir.sum()), v_dp_tot,
                              float(v_peer_dir.sum()), b2, gain, True)


def shared_shift_profile(m_list, n_list, s_list, N_list, V, evals, evecs, min_snr=3.0):
    """Class-pooled empirical-Bayes estimate of the per-direction shift energy (shift model 'shared').

    For every class with a local mean and a usable peer mean, the direction-wise excess of the local-peer gap
    over its sampling + DP noise is an unbiased estimate of beta_{k,i}^2; averaging over classes estimates a
    shift profile shared by the classes of a site (e.g. acquisition effects). Returns None if unavailable.
    """
    lam = np.maximum(evals, 1e-12)
    acc, cnt = np.zeros(len(lam)), 0
    for m, n, S, N in zip(m_list, n_list, s_list, N_list):
        if m is None or n < 1 or not (V == 0 or N > min_snr * math.sqrt(V)):
            continue
        g = evecs.T @ (m - S / N)
        acc += g ** 2 - lam / n - lam / N - V / N ** 2
        cnt += 1
    if cnt == 0:
        return None
    prof = np.maximum(acc / cnt, 0.0)
    return prof if prof.sum() > 0 else None


def absent_class_prototype(s_peer: np.ndarray, n_peer_tilde: float, V: float, sep2: float,
                           *, rule: str = 'gate', min_snr: float = 3.0, ratio: float = 0.5):
    """Prototype for a class the target has (almost) never observed.

    With no local mean there is no gap from which to estimate the peer error, so the
    public DP variance is the only available reliability information. Rule 'gate'
    includes the noisy peer mean only if its expected DP error V(d+1)/n~^2 is below
    `ratio` x sep2, where sep2 is the target's own median squared distance between
    observed class means (a local scale for 'how far apart classes are'). 'raw'
    always includes it (previous behaviour); 'drop' never does.
    """
    d = s_peer.shape[0]
    if not (V == 0 or n_peer_tilde > min_snr * math.sqrt(V)) or rule == 'drop':
        return None
    v_dp = dp_variance(V, d, n_peer_tilde)
    if rule == 'gate' and v_dp > ratio * sep2:
        return None
    return s_peer / n_peer_tilde


def forecast_weight_upper_bound(n_local: int, mu_norm2: float, n_peer: float, V: float, d: int) -> float:
    """Pre-release bound on the attainable weight / fraction of local error removable.

    Uses only quantities a site can anticipate before any release: its own count,
    an assumed ||mu||^2, expected peer counts and the public noise variance.
    Fraction of local prototype MSE removable <= v_L / (v_L + v_DP).
    """
    if n_local < 2:
        return 1.0
    v_l = max(0.0, 1.0 - mu_norm2) / (n_local - 1)
    v_d = V * (d + 1) / max(n_peer, 1e-12) ** 2
    return v_l / (v_l + v_d)


# ----------------------------------------------------------------------------
# Classifier on (fused) prototypes: shared-covariance Gaussian discriminant
# ----------------------------------------------------------------------------
class PrototypeLDA:
    """LDA scores x^T S^-1 mu_k - mu_k^T S^-1 mu_k / 2 + log pi_k.

    S is the target's own Ledoit-Wolf pooled within-class covariance (never
    released). Classes without any prototype receive score -inf.
    """

    def __init__(self, protos: list[np.ndarray | None], x_local: np.ndarray, y_local: np.ndarray,
                 local_means: dict, log_prior: np.ndarray, cov: str = 'lw'):
        from sklearn.covariance import LedoitWolf
        d = x_local.shape[1]
        resid = np.vstack([x_local[y_local == k] - local_means[k] for k in local_means
                           if (y_local == k).sum() > 0])
        if cov == 'iso' or len(resid) < 3:
            prec = np.eye(d) / max(resid.var(axis=0).mean(), 1e-6) if len(resid) else np.eye(d)
        else:
            prec = LedoitWolf(assume_centered=True).fit(resid).precision_
        self.valid = np.array([p is not None for p in protos])
        M = np.vstack([p if p is not None else np.zeros(d) for p in protos])
        self.A = M @ prec                      # K x d
        self.b = -0.5 * np.einsum('kd,kd->k', self.A, M) + log_prior
        self.b[~self.valid] = -np.inf

    def scores(self, x):
        return x @ self.A.T + self.b

    def predict(self, x):
        return self.scores(x).argmax(1)


def class_log_prior(counts: np.ndarray, absent_mass: float = 0.05) -> np.ndarray:
    """Uniform over locally observed classes (optimal for balanced accuracy when the
    target label set is the observed one); small relative mass for unobserved classes."""
    present = counts > 0
    w = np.where(present, 1.0, absent_mass)
    return np.log(w / w.sum())
