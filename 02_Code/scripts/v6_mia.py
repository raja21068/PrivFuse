"""Empirical privacy audit of the released packets (Deviation 4, item 3b).

(a) Worst-case (DP-adversary) attack: the attacker knows every record except the target and observes the
    packet; Neyman-Pearson score <P~ - S_without, (x,1)/sqrt(2)>. Its ROC must lie under the
    (eps, delta) bound TPR <= e^eps FPR + delta; with the analytic Gaussian calibration the exact trade-off
    is Gaussian with mean shift sqrt(2)/sigma.
(b) Realistic attack: the attacker knows the candidate image and its label and scores cos(x, p~_k), the
    cosine to the noisy class mean of a site's packet; members = that site's training records,
    non-members = the same site's official-test records.
"""
import json
import math
import sys
from pathlib import Path

import numpy as np
from scipy.stats import norm
from sklearn.metrics import roc_auc_score, roc_curve

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from trustfed_v6.fusion import analytic_gaussian_sigma, release_packet, SENSITIVITY  # noqa: E402
import importlib.util  # noqa: E402

spec = importlib.util.spec_from_file_location('runner', Path(__file__).resolve().parent / 'v6_run_experiments.py')
R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
K = 8


def tpr_at(fpr, tpr, target):
    return float(np.interp(target, fpr, tpr))


def main(features='../02_Code/features/fedisic_biomedclip.npz', out='../04_Outputs/results/v6/analysis', trials=4000):
    z = np.load(features)
    X = R.project(z['x'], 64)
    Y, CEN, TEST = z['y'], z['center'], z['official_test']
    rng = np.random.default_rng(424242)
    res = {'worst_case': [], 'realistic': []}
    site = 5  # smallest site: the most exposed one
    tr = np.where((CEN == site) & ~TEST)[0]
    te = np.where((CEN == site) & TEST)[0]
    for eps in (0.25, 0.5, 1, 2, 4, 8):
        sigma = analytic_gaussian_sigma(eps, 1e-5)
        # (a) worst case
        s_in, s_out = [], []
        for t in range(trials):
            i = rng.choice(tr)
            rest = tr[tr != i]
            S_wo = release_packet(X[rest], Y[rest], K, 0.0, rng)
            u = np.concatenate([X[i], [1.0]]) / math.sqrt(2)
            k = Y[i]
            P_in = release_packet(X[tr], Y[tr], K, sigma, rng)
            P_out = release_packet(X[rest], Y[rest], K, sigma, rng)
            s_in.append(float((P_in[k] - S_wo[k]) @ u))
            s_out.append(float((P_out[k] - S_wo[k]) @ u))
        yb = np.r_[np.ones(trials), np.zeros(trials)]
        sc = np.r_[s_in, s_out]
        fpr, tpr, _ = roc_curve(yb, sc)
        mu = SENSITIVITY / sigma
        theo_auc = float(norm.cdf(mu / math.sqrt(2)))
        res['worst_case'].append(dict(eps=eps, sigma=sigma, auc=float(roc_auc_score(yb, sc)), auc_theory=theo_auc,
                                      tpr_at_fpr_0p01=tpr_at(fpr, tpr, 0.01),
                                      tpr_at_fpr_0p01_theory=float(norm.cdf(norm.ppf(0.01) + mu)),
                                      dp_bound_tpr_at_fpr_0p01=min(1.0, math.exp(eps) * 0.01 + 1e-5),
                                      max_violation_resolvable=float(np.max(tpr - (np.exp(eps) * np.minimum(1.0, fpr + 3.0 / trials) + 1e-5)))))
    for eps in (0.25, 1, 4, float('inf')):
        sigma = 0.0 if math.isinf(eps) else analytic_gaussian_sigma(eps, 1e-5)
        aucs = []
        for c in range(6):
            trc = np.where((CEN == c) & ~TEST)[0]
            tec = np.where((CEN == c) & TEST)[0]
            vals = []
            for rep in range(20):
                P = release_packet(X[trc], Y[trc], K, sigma, rng)
                proto = P[:, :-1] / np.maximum(P[:, -1:], 1e-9)
                proto = proto / np.maximum(np.linalg.norm(proto, axis=1, keepdims=True), 1e-12)
                sm = np.sum(X[trc] * proto[Y[trc]], 1)
                sn = np.sum(X[tec] * proto[Y[tec]], 1)
                vals.append(roc_auc_score(np.r_[np.ones(len(sm)), np.zeros(len(sn))], np.r_[sm, sn]))
            aucs.append(float(np.mean(vals)))
        res['realistic'].append(dict(eps=eps, auc_per_center=[round(a, 4) for a in aucs],
                                     auc_mean=float(np.mean(aucs)), auc_max=float(np.max(aucs))))
    res['note'] = ('Worst-case attack on center C5 (smallest); realistic attack on all centers, 20 releases each. '
                   'Realistic AUC at eps=inf measures leakage of the exact class mean itself.')
    Path(out, 'mia_summary.json').write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()
