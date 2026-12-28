"""Minimal example on SYNTHETIC data: one target institution with few samples and four peers that share private prototypes.
Run from the repository root: python example.py"""
import importlib.util
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '02_Code/src'))
os.environ['TRUSTFED_K'] = '4'  # number of classes
from trustfed_v6.fusion import analytic_gaussian_sigma, release_packet  # noqa: E402

spec = importlib.util.spec_from_file_location('eb', ROOT / '02_Code/scripts/kbs_eb_baseline.py')
eb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eb)

K, d, n_local = 4, 64, 16
rng = np.random.default_rng(0)
centers = rng.normal(size=(K, d))


def institution(n, shift, balanced=False):
    """Unit-length features of n samples; every institution has its own shift."""
    y = np.arange(n) % K if balanced else rng.integers(K, size=n)
    x = centers[y] + shift + rng.normal(scale=2.5, size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True), y


def new_shift(): return 0.3 * rng.normal(size=d)


# 1. each peer releases one noisy packet of class sums and counts: (epsilon, delta)-DP per record
sigma = analytic_gaussian_sigma(epsilon=1.0, delta=1e-5)
peers = [institution(2000, new_shift()) for _ in range(4)]
packet = sum(release_packet(x, y, K, sigma, rng) for x, y in peers)
V = len(peers) * sigma ** 2  # known noise variance of the summed packet

# 2. the target fuses its own prototypes with the peer prototypes (EB-Shrink with offset correction)
shift = new_shift()
x, y = institution(n_local, shift, balanced=True)
x_test, y_test = institution(4000, shift)
counts = np.bincount(y, minlength=K)
evals, _ = eb.R.within_class_eig(x, y, counts)
fused = eb.eb_protos(x, y, counts, packet, V, d, evals, oc=True)
local = [x[y == k].mean(0) for k in range(K)]

# 3. the same LDA classifier with local and with fused prototypes
for name, prototypes in (('local prototypes', local), ('fused prototypes', fused)):
    prediction, _ = eb.R.lda_predict(prototypes, x, y, x_test)
    bacc = np.mean([(prediction[y_test == k] == k).mean() for k in range(K)])
    print(f'{name}: balanced accuracy {100 * bacc:.1f}%')
