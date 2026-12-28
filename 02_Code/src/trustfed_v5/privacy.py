"""Privacy protocol for a one-shot, per-privacy-unit clipped prototype release.

This protects a RELEASED VECTOR, not a private local head or a downstream
prediction API. Add/remove adjacency is assumed, one bounded contribution
per privacy unit, and the server sees no unnoised contribution. Repeated
releases must be composed. No client identities/participation privacy.
"""
from dataclasses import dataclass
import math
import secrets
import numpy as np


@dataclass(frozen=True)
class PrivacyParameters:
    clip_norm: float = 2.0
    noise_multiplier: float = 1.0
    delta: float = 1e-5
    unit: str = 'record'

    def validate(self) -> None:
        if not (self.clip_norm > 0 and math.isfinite(self.clip_norm)):
            raise ValueError('clip_norm must be finite and positive')
        if not (self.noise_multiplier > 0 and math.isfinite(self.noise_multiplier)):
            raise ValueError('noise_multiplier must be finite and positive')
        if not (0 < self.delta < 1):
            raise ValueError('delta must lie in (0,1)')
        if self.unit not in ('record','patient'):
            raise ValueError('unit must be record or patient')


def gaussian_secure(shape, std: float) -> np.ndarray:
    """Sample Gaussian noise using OS entropy + Box-Muller, no stored seed.

    This is a CSPRNG-based research implementation; independent security
    audit remains necessary before deployment. Not bitwise reproducible.
    """
    shape = tuple(shape)
    n = math.prod(shape)
    if std <= 0:
        raise ValueError('std must be > 0')
    if n == 0:
        return np.empty(shape, dtype=np.float64)
    # 53-bit uniform fractions strictly between 0 and 1.
    bits = np.frombuffer(secrets.token_bytes(n * 16), dtype=np.uint64)
    u1 = ((bits[:n] >> 11).astype(np.float64) + 0.5) / (2.0**53)
    u2 = ((bits[n:] >> 11).astype(np.float64) + 0.5) / (2.0**53)
    z = np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)
    return (std * z).reshape(shape)


def one_unit_vectors(x: np.ndarray, y: np.ndarray, units: np.ndarray,
                     classes: int, clip_norm: float) -> np.ndarray:
    """Each unit contributes a class-specific (sum feature, count) vector.

    For multiple records belonging to a patient, sum across ALL records and
    classes THEN clip the ENTIRE patient vector to L2 <= clip_norm.
    No privacy-unit identifier is included in the released vector.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    units = np.asarray(units)
    if x.ndim != 2 or len(x) != len(y) or len(x) != len(units):
        raise ValueError('Expected x[N,D], y[N], units[N]')
    if len(x) == 0 or not np.isfinite(x).all() or np.any((y < 0)|(y >= classes)):
        raise ValueError('Empty, nonfinite, or invalid labels')
    if clip_norm <= 0:
        raise ValueError('Clip norm must be positive')
    norms = np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    features = x / norms
    uniq, inverse = np.unique(units.astype(str), return_inverse=True)
    contributions = np.zeros((len(uniq), classes, x.shape[1] + 1), dtype=np.float64)
    for i, (cls, uid) in enumerate(zip(y, inverse)):
        contributions[uid, cls, :-1] += features[i]
        contributions[uid, cls, -1] += 1.0
    flat = contributions.reshape(len(uniq), -1)
    norms = np.linalg.norm(flat, axis=1, keepdims=True)
    factors = np.minimum(1.0, clip_norm / np.maximum(norms, 1e-12))
    return flat * factors


def release_packet(x, y, units, classes: int, params: PrivacyParameters,
                   *, unsafe_demo_seed: int | None = None):
    """Release a single locally noised vector (a one-shot DP transcript).

    NO cryptographic secure aggregation is implemented. Every packet is
    individually noised BEFORE being visible to a simulated coordinator.
    unsafe_demo_seed is FOR SYNTHETIC SOFTWARE TESTING ONLY and must never
    be used when making real-world differential privacy guarantees.
    """
    params.validate()
    unit_rows = one_unit_vectors(x, y, units, classes, params.clip_norm)
    summed = unit_rows.sum(axis=0)
    std = params.clip_norm * params.noise_multiplier
    if unsafe_demo_seed is None:
        noise = gaussian_secure(summed.shape, std)
    else:
        noise = np.random.default_rng(unsafe_demo_seed).normal(0.0, std, summed.shape)
    noised = summed + noise
    return noised.reshape(classes, np.asarray(x).shape[1] + 1)


def zcdp_to_epsilon(noise_multiplier: float, delta: float, releases: int = 1) -> dict:
    """Conservative zCDP composition for fixed/add-remove adjacency.

    Gaussian L2 sensitivity C, Gaussian std sigma*C -> rho=1/(2sigma^2)
    per release. No amplification, and `releases` counts ALL releases on
    the same dataset, including hyperparameter sweeps that are disclosed.
    """
    if noise_multiplier <= 0 or not math.isfinite(noise_multiplier):
        raise ValueError('Gaussian multiplier must be positive')
    if not (0 < delta < 1) or releases < 1:
        raise ValueError('Invalid delta or releases')
    rho = releases / (2.0 * noise_multiplier ** 2)
    epsilon = rho + 2.0 * math.sqrt(rho * math.log(1.0 / delta))
    return {'rho': rho, 'epsilon_upper_bound': epsilon,
            'delta': delta, 'releases_composed': releases,
            'neighboring_relation': 'add/remove one privacy unit'}
