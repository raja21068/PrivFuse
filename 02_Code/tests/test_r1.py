"""Checks for the revision runner: privacy sensitivity of the new packets, and the metric claims."""
import importlib.util
import math
from pathlib import Path

import numpy as np

s = importlib.util.spec_from_file_location('r1', Path(__file__).resolve().parents[1] / 'scripts/r1_run.py')
r1 = importlib.util.module_from_spec(s); s.loader.exec_module(r1)


class Zero:  # generator returning no noise
    def normal(self, loc=0, scale=1, size=None): return np.zeros(size)
    def laplace(self, loc=0, scale=1, size=None): return np.zeros(size)


def unit(n, d, seed=0):
    x = np.random.default_rng(seed).normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def test_vpp_release_budget():
    """Worst case per-record change, in noise units, never exceeds that of the isotropic packet (sqrt(2)/s)."""
    d = 64; dA = int(round(r1.BETA * d)); aA, aB = math.sqrt(dA / d), math.sqrt(1 - dA / d)
    wA = aB / (aA + aB); s = r1.sig(0.9, 1e-5)
    sA, sB = s * aA / math.sqrt(wA), s * aB / math.sqrt(1 - wA)
    worst = (aA / sA) ** 2 + (aB / sB) ** 2 + (1 / s) ** 2
    assert worst <= 2 / s ** 2 * (1 + 1e-9)
    x = unit(400, d); y = np.zeros(400, int)
    p, _ = r1.vpp_packet(x[:1], y[:1], 1.0, Zero(), True)
    assert np.linalg.norm(p[0, :d]) <= 1 + 1e-9 and p[0, d] == 1
    E = np.array([r1.vpp_packet(x[:1], y[:1], 1.0, np.random.default_rng(i), False)[0][0] for i in range(4000)])
    sd = np.sort(E[:, :d].std(0)); s1 = r1.sig(1.0, 1e-5)
    assert np.allclose(sd[:dA].mean(), s1 * aA / math.sqrt(wA), rtol=.03)
    assert np.allclose(sd[dA:].mean(), s1 * aB / math.sqrt(1 - wA), rtol=.03)


def test_moment_sensitivity():
    x = unit(1, 16)
    S1, n, S2 = r1.moments_packet(x, np.array([0]), 0.0, np.random.default_rng(0), False)
    iu = np.triu_indices(16, 1)
    sq = (S1 ** 2).sum() + (n ** 2).sum() + (np.diag(S2) ** 2).sum() + 2 * (S2[iu] ** 2).sum()
    assert abs(sq - 3) < 1e-9
    N = np.stack([r1.sym_noise(np.random.default_rng(i), 16, 2.0) for i in range(3000)])
    assert np.allclose(N, N.transpose(0, 2, 1))
    assert abs(N[:, 0, 0].std() - 2) < .1 and abs(N[:, 0, 1].std() - math.sqrt(2)) < .1


def test_maha_equals_euclid_when_isotropic():
    d = 16; rng = np.random.default_rng(1); y = np.repeat(np.arange(2), 8); x = unit(16, d, 2)
    n = np.bincount(y, minlength=r1.K); V = 4.0
    peer = np.zeros((r1.K, d + 1)); peer[:2, :d] = 200 * unit(2, d, 3) + rng.normal(0, 2, (2, d)); peer[:2, d] = 200
    ev, U = np.full(d, .01), np.eye(d)
    for oc in (False, True):
        a = r1.eb_maha(x, y, n, peer, V, d, ev, U, oc); b = r1.EB.eb_protos(x, y, n, peer, V, d, ev, oc)
        assert all(np.allclose(p, q) for p, q in zip(a[:2], b[:2]))


def test_directionwise_oracle_is_metric_invariant():
    """For fixed eigenvectors, minimising sum_i c_i R_i(w_i) gives the same w for every c > 0; one scalar weight does not."""
    rng = np.random.default_rng(4); A, D = rng.uniform(.01, 1, 8), rng.uniform(.01, 1, 8)
    W = np.linspace(0, 1, 20001)[:, None]; risk = (1 - W) ** 2 * A + W ** 2 * D
    c = rng.uniform(.1, 10, 8)
    assert np.array_equal(risk.argmin(0), (c * risk).argmin(0))
    assert risk.sum(1).argmin() != (c * risk).sum(1).argmin()
