# R1 revision experiments: frozen plan (2026-12-28)

Written before any test-set result of the new configurations or new methods was computed. Exploratory relative to the original study:
the datasets, including TCGA-STAD, have been analysed before. All results are reported whatever their direction.

Known before freezing: stored d=64 / seed 20261012 results on all datasets; stored Fed-ISIC2019 results for CLIP ViT-L/14 and
d = 16, 32, 128 (v6). The runner was checked on 2 repetitions of the stored configuration (exact reproduction, 1,088 values).
Gaussian-head shrinkage was chosen on the Fed-ISIC2019 DEVELOPMENT split (5 repetitions): gamma = 0.5, used for every dataset.

## Runs (epsilon = 1, delta = 1e-5, n_b = 16 and 64, 20 repetitions unless stated)
A. Projection seeds 20261013-20261017 (5 new), BiomedCLIP, d = 64: Fed-ISIC2019, Camelyon17, TCGA-CRC-DX, TCGA-STAD.
B. d = 16, 32, 128, seed 20261012, same four datasets.
C. Encoder CLIP ViT-L/14-336, d = 64: Fed-ISIC2019, Camelyon17, TCGA-CRC-DX (same images and splits as BiomedCLIP).
D. Main configuration, epsilon = 1 and 4, all four datasets, with the new baselines.

## New methods
- eb_maha, eb_maha_oc: EB-Shrink(+OC) with every error term measured in the LDA metric (R2.5).
- vpp_count / vpp_global / vpp_dppl: VPDR perturbation (arXiv 2604.27833) with its recommended subspace ratio 0.2 and budget split 0.1,
  one round, followed by FedProto-style, Global-DP and DPPL inference. VPDR's clipping regulariser needs local training and is not used.
- vppfree_*: the same with a NON-private choice of dimensions and the full budget. Not a private method; diagnostic upper reference.
- dpfedpft, dpfedpft_local: DP-FedPFT (arXiv 2402.01862), one full-covariance Gaussian per client and class, 100 synthetic features each,
  logistic-regression head; `_local` adds the target's real local samples.
- dpgh: one-shot DP Gaussian head (pooled class means and covariance; GH-OFL-style, our DP version), gamma = 0.5.
All are matched re-implementations at the same per-client (epsilon, delta), not official code.

## Analysis (scripts/r1_report.py, hashed below)
Unit: institution, averaged over repetitions. TCGA: institutions with both classes in the test set. 95% percentile bootstrap over
institutions, stratified by dataset, 5,000 draws. Development set = 6 + 5 + 10 institutions; TCGA-STAD (5) reported separately.
No multiplicity correction; intervals are descriptive.

Claims checked in every configuration of A-C:
- C1 Sharing helps with 16 samples: EB-Shrink+OC minus Local LDA > 0, interval excludes 0.
- C2 Direction-wise weighting adds nothing relevant: upper limit of PrivFuse minus EB-Shrink+OC < 1 point (n_b = 16 and 64).
- C3 Pooling depends on shift, n_b = 64: Global-DP minus Local LDA < 0 on Fed-ISIC2019 and > 0 on Camelyon17 (point estimates).
- C4 DPPL is at least as good as EB-Shrink+OC on TCGA-CRC-DX (point estimate).
- C5 (R2.5) eb_maha_oc and eb_shrink_oc are practically equivalent: interval within +/-1 point. If not, report the better one.
A claim is called robust only if it holds in every configuration; otherwise the number of configurations is reported.


---
# Addendum A (2026-12-28, written AFTER the R1 results were analysed, BEFORE this check was run)

Reason: DPPL, Global-DP, DP-FedPFT and the DP Gaussian head pool the packets of ALL institutions, including the target's own packet, which is
computed from its full training set. The fusion methods see only peer packets and n_b = 16 or 64 local samples. The global methods may
therefore gain from information that the fusion methods do not have.
Check (scripts/r1_loo.py, frozen r1_run.py unchanged): repeat the global methods with the target's packet removed ("loo"), and evaluate the
DP Gaussian head in every configuration of A-C as well. DP-FedPFT loo: main configuration only. gamma stays 0.5.
Question: does the ranking of global methods against EB-Shrink+OC survive? Main tables will show whichever version is fair (loo) or both.
All results are reported whatever their direction.
