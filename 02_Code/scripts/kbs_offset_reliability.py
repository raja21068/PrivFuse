"""Exploratory (journal revision, round 7): is the reliability of the estimated common-mode offset associated with
whether offset correction helps? For every (institution, run, n_b) at eps=1:
  dOC  = BACC(EB-Shrink+OC) - BACC(EB-Shrink)     (from the stored kbs_eb_baseline runs; same splits and packets)
  a_hat = sum_k pi_k (m_k - p_k)                  (exactly as in the offset correction)
  Var_iid(a_hat) = sum_k pi_k^2 (tr S / n_k + tr S / N_k + V d / N_k^2)
  Var_cl(a_hat)  = same, with tr S / n_k replaced by a patient-cluster-robust variance of the local class mean
  SNR = ||a_hat||^2 / Var(a_hat)   (about 1 when the estimated offset is indistinguishable from noise)
Usage: TRUSTFED_K=<K> python kbs_offset_reliability.py <features.npz> <eb.csv> <out.csv>"""
import importlib.util
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location('ext', HERE.parent / 'v6_extended.py')
E = importlib.util.module_from_spec(spec)
spec.loader.exec_module(E)
R, K = E.R, E.K


def cluster_var_mean(x, units):
    """Patient-cluster-robust variance (trace) of the mean of x."""
    n = len(x)
    if n < 2:
        return np.nan
    r = x - x.mean(0)
    tot = 0.0
    for u in np.unique(units):
        s = r[units == u].sum(0)
        tot += float(s @ s)
    return tot / n ** 2


def main(path, eb_path, out):
    z = np.load(path)
    X = R.project(z['x'], 64)
    Y, CEN, TEST = z['y'], z['center'], z['official_test']
    UNIT = z['unit'] if 'unit' in z.files else None
    centers = sorted(np.unique(CEN))
    tr = {c: np.where((CEN == c) & ~TEST)[0] for c in centers}
    sigma = E.analytic_gaussian_sigma(1.0, 1e-5)
    rows = []
    for r in range(20):
        prng = np.random.default_rng([r, 1000, 99, 64])
        # same per-eps generator as kbs_eb_baseline.py (eps = 1)
        pk = {c: E.release_packet(X[tr[c]], Y[tr[c]], K, sigma, prng) for c in centers}
        for c in centers:
            idx = np.random.default_rng([r, int(c), 7]).permutation(tr[c])
            pool = idx[int(round(0.3 * len(idx))):]
            peers = [j for j in centers if j != c]
            V = sigma ** 2 * len(peers)
            peer = sum(pk[j] for j in peers)
            for nb in (16, 64):
                loc = pool if nb >= len(pool) else np.random.default_rng([r, int(c), int(nb), 11]).choice(pool, nb, replace=False)
                xl, yl = X[loc], Y[loc]
                ul = UNIT[loc] if UNIT is not None else None
                counts = np.bincount(yl, minlength=K)
                evals, _ = E.eig(xl, yl, counts)
                trS = float(np.maximum(evals, 1e-12).sum())
                ok = np.array([peer[k, 64] > 3 * math.sqrt(V) for k in range(K)])
                pres = (counts > 0) & ok
                if pres.sum() == 0:
                    continue
                ks = np.where(pres)[0]
                pi = counts[ks] / counts[ks].sum()
                a = sum(p_ * (xl[yl == k].mean(0) - peer[k, :64] / peer[k, 64]) for p_, k in zip(pi, ks))
                v_iid = sum(p_ ** 2 * (trS / counts[k] + trS / peer[k, 64] + V * 64 / peer[k, 64] ** 2) for p_, k in zip(pi, ks))
                if ul is not None:
                    v_cl = sum(p_ ** 2 * ((cluster_var_mean(xl[yl == k], ul[yl == k]) if counts[k] > 1 else trS)
                                          + trS / peer[k, 64] + V * 64 / peer[k, 64] ** 2) for p_, k in zip(pi, ks))
                else:
                    v_cl = np.nan
                rows.append(dict(center=int(c), rep=r, budget_label=str(nb), a2=float(a @ a), v_iid=v_iid, v_cl=v_cl,
                                 n_obs_classes=int(pres.sum()), n_patients=len(np.unique(ul)) if ul is not None else np.nan))
        print('rep', r, flush=True)
    d = pd.DataFrame(rows)
    eb = pd.read_csv(eb_path); eb['budget_label'] = eb.budget_label.astype(str)
    eb = eb[eb.eps == 1.0].pivot_table(index=['center', 'rep', 'budget_label'], columns='method', values='bacc').reset_index()
    eb['dOC'] = (eb['eb_shrink_oc'] - eb['eb_shrink']) * 100
    d = d.merge(eb[['center', 'rep', 'budget_label', 'dOC']], on=['center', 'rep', 'budget_label'])
    d['snr_iid'] = d.a2 / d.v_iid
    d['snr_cl'] = d.a2 / d.v_cl
    d.to_csv(out, index=False)


if __name__ == '__main__':
    main(*sys.argv[1:4])
