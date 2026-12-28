# v6 analysis plan — frozen before any v6 test-set outcome was computed

**Frozen:** 12 October 2026, after feature extraction and unit tests, before the first run of
`scripts/v6_run_experiments.py`. The plan was written by the analyst (Claude Code session)
and has not been externally registered; it is a time-stamped internal commitment.
Changes made after seeing outcomes are listed in the "Deviations" section and must be reported.

## Research question
When does a target institution benefit from fusing its own class prototypes with
leave-target-out, record-level differentially private peer prototypes, and can this
benefit be *forecast* from the public noise variance, local counts and peer counts?

## Data
Fed-ISIC2019 (flwrlabs/fed-isic2019, revision d1457caea44f57dfe855bcf67e2ec09bb06781e9),
six source-center partitions, official train/test split. Frozen encoders: BiomedCLIP
(primary), OpenAI CLIP ViT-L/14-336 (secondary). Record-level privacy unit only.

## Splits (per target center c, repetition r)
* Official test of c: evaluation only.
* Official train of c: shuffled with seed (r, c); 30 % audit pool (used only by gated variants),
  remainder = local pool; the local training set is a random subset of size n_b of the local pool
  (n_b in {16, 32, 64, 128, 256, all}).
* Peers release packets from their full official train sets; the target's own packet is never used
  by the target except in the DPPL-style global-prototype proxy (which includes all sites by design).
* Repetitions: R = 20. DP noise: one packet per site per (r, epsilon), reused by every method.

## Privacy
Analytic Gaussian mechanism, sensitivity sqrt(2) (unit-norm feature + count in one class slot),
delta = 1e-5, epsilon in {0.25, 0.5, 1, 2, 4, 8, inf}. Simulations use a seeded PRNG
(not a deployable DP implementation). Features are projected with a public seeded Gaussian
matrix to d and renormalised before release.

## Primary analysis (confirmatory within this study)
* Encoder BiomedCLIP, projection d = 64, epsilon = 1, n_b = 64.
* Endpoint: center-unweighted mean balanced accuracy on official test.
* Contrast P1: `shrink_dp` (proposed) minus `local_lda` (same classifier, local prototypes).
* Contrast P2: `shrink_dp` minus `dp_global_lda` (DPPL-style global DP prototypes, same classifier).
* Contrast P3: `shrink_dp` minus `count_fusion` (FedProto-style count weighting of DP prototypes).
* Inference: per-center mean difference over repetitions (repetitions are NOT independent
  institutions); center-level sign pattern reported for all six centers; exact sign-flip test across
  the six centers reported as exploratory only.

## Mechanism analysis (pre-specified)
* M1: Forecast calibration — per (center, class) with >= 20 official-test records, compare predicted
  prototype-MSE gain (`forecast_gain`) with realized gain, using the unbiased realized error
  ||mu_hat - m_test||^2 - v_test.
* M2: Pre-release bound — fraction of local error removable vs epsilon and d.
* M3: Ablation `shrink_nodp` (same estimator, DP variance term set to zero).

## Secondary
All epsilon x n_b x d grid points; CLIP-L encoder; macro-F1; gated (LTT/paired exact binomial)
variants; RiskCoupled-v5 + LTT; local logistic regression on native features; non-private pooled
logistic regression (reference only, not privacy matched).

## Stopping / falsification rule
If P1 is not positive at >= 4 of 6 centers at the primary setting, or P2 and P3 are not positive on
average, the manuscript is written as a characterisation/negative study rather than a methods win.

## Deviations
(none at freeze time)

### Deviation 1 (12 Oct 2026, before any full run)
A one-repetition smoke run (BiomedCLIP, d=64, eps=1, n_b=64) was evaluated on the official test
set to check the pipeline. Its outcomes were seen by the analyst. Observed: shrink_dp ~ local_lda,
worse at center 1; pooled non-private LR far better than all local methods; v5 RiskCoupled head
predicts mostly the majority class. Consequence: all subsequent method/design iteration uses
`--dev` (development split = 25 % of each center's official train, fixed seed), and the official
test is re-run only once with the final frozen design. Any design changes made in response to the
smoke run are listed below and the smoke result file is retained (results/v6/smoke).

### Deviation 2 (12 Oct 2026) — design iterations on the development split only
Dev runs dev1–dev5 (results/v6/dev) evaluated on a held-out 25 % of official train; the official
test was not used. Findings that changed the design:
1. Scalar DP-aware weight == scalar DP-unaware weight (the noise variance is absorbed by the gap
   estimate of the shift). Kept as an ablation (`shrink_dp` vs `shrink_nodp`) and as an analytical result.
2. Added direction-wise (spectral) fusion using the target's pooled within-class covariance
   (`shrink_spec`), which also defines the local variance for n_k = 1.
3. Tested a DP-variance gate for locally absent classes; it did not help on dev and was NOT adopted
   (absent classes use the raw peer mean).
4. Added common-mode offset correction of peer means (`privfuse_oc`), a post-processing of released
   packets using the target's own class proportions and class means.
**Final proposed method = `privfuse_oc`.** Primary contrasts P1-P3 are re-targeted from `shrink_dp`
to `privfuse_oc` (same comparators, endpoint, setting: BiomedCLIP, d=64, eps=1, n_b=64).
Because this change was driven by development data, the primary analysis is confirmatory only with
respect to the official test, which is evaluated once in run `results/v6/final`.
Gated variants are now `privfuse_oc+gate` and `dp_global_lda+gate`.

### Deviation 3 (12 Oct 2026) — post hoc, exploratory extension added AFTER the final test results were seen
Motivation: at the primary setting PrivFuse (LDA) was below local logistic regression. Pre-specified now,
before any dev or test run of it: `ens_privfuse_lr` = average of the class-posterior probabilities of local
class-balanced LR (classes absent locally get probability 0) and of PrivFuse-LDA (softmax of LDA scores).
Control: `ens_local_lr_lda` = same average with local LDA instead of PrivFuse-LDA. No hyperparameters.
Contrast of interest: ens_privfuse_lr − ens_local_lr_lda and − local_lr, all settings of the primary grid.
It will be checked on the dev split first (to catch bugs) and then run once on the official test.
Results are labelled exploratory in the manuscript irrespective of outcome.

### Deviation 4 (12 Oct 2026) — reviewer-driven extensions, specified BEFORE running any of them
All are post hoc relative to the original plan and reported as such.
1. **Prototype-anchored logistic regression (`anchored_lr_privfuse`)** — pre-specified design, no new
   hyperparameters: the class-balanced multinomial LR objective of the local LR baseline
   (C * sum_i w_i CE + 1/2 ||theta||^2, C = 1) with the ridge centre moved from 0 to the PrivFuse-LDA
   coefficients theta0 = [A, b] (MAP estimate under a Gaussian prior centred on the prototype classifier).
   Control: `anchored_lr_local` (theta0 = local-LDA coefficients). Contrast of interest:
   anchored_lr_privfuse - anchored_lr_local and - local_lr. Checked on the dev split for bugs, then run once on
   the official test (BiomedCLIP and CLIP-L, d = 64, eps in {0.25,0.5,1,2,4,8,inf}, all n_b, 20 reps).
2. **Privacy-matched iterative baseline:** DP-FedAvg on linear heads, full-batch noisy gradient sums
   (sensitivity 2 per record without clipping, since ||p - e_y|| <= sqrt(2) and ||(x,1)|| = sqrt(2)), T rounds
   composed in zCDP to the same (eps, delta) per site, followed by local anchored LR fine-tuning
   (`dpfedavg_ft`). T and the learning rate are chosen on the dev split only, from T in {10, 30} and lr in
   {0.5, 2}. Non-private FedAvg + the same fine-tuning (`fedavg_ft`) is a reference.
3. **Privacy audit:** (a) the primary setting re-run with OS-entropy (CSPRNG) noise; (b) membership inference
   on released packets: an optimal Neyman–Pearson attacker knowing all but one record (worst case,
   compared with the DP trade-off curve) and a realistic attacker scoring the cosine to the noisy class mean
   (members vs official-test non-members).
4. **Clinical metrics** at the primary setting: melanoma sensitivity and specificity, macro AUROC, ECE
   (15 bins), confusion matrices.
5. **Sensitivity analyses** (eps in {1, 4}, n_b in {16, 64}): delta in {1e-5, 1e-6, 1e-8}; absent-class prior
   mass in {0.01, 0.05, 0.2}; covariance estimator LW / OAS / isotropic; local LR with C in {0.1, 1, 10} and
   inner-CV tuning; number of peer centers in {1, ..., 5} (random peer subsets).
6. **Cost:** wall-clock time per site and bytes communicated.
7. **Statistics:** linear mixed model of per-(center, repetition) differences with a random center intercept.
8. **Second-order bound** for the ratio estimator, plus an empirical check of N/sqrt(V) in the experiments.

### Deviation 4, item 9 — external replication on Camelyon17-WILDS (specified before download completed)
Data: HF `wltjr1007/Camelyon17-WILDS`, revision d784d5344ba6c967f83f9f3d9b2f1e2a4d6eb78f (five hospitals,
lymph-node histopathology patches 96x96, binary tumour label, patient IDs). Per hospital, a fixed public seed
assigns 30 % of patients (rounded, >= 1) to the test set (patient-disjoint split) and caps each patient at
600 randomly chosen patches (seeded) to bound feature-extraction cost. Encoder BiomedCLIP, d = 64, the
frozen v6 design (PrivFuse, unchanged code and settings), the same comparators, eps grid, local budgets and
20 repetitions as Fed-ISIC. Privacy unit (a) record (patch), primary for comparability; (b) patient, with
one joint clipped contribution per patient at clip norm B = 10*sqrt(2) (equivalent to ten unclipped
patches), as a secondary analysis. No design changes will be made on Camelyon data.

## v7 revision plan (13 Oct 2026) — response to external review (score 6.1), specified BEFORE any v7 run
Chronology so far: (1) plan frozen; (2) smoke test-set look (Deviation 1); (3) design iterated on dev (Dev. 2);
(4) single final test run; (5) post hoc ensemble (Dev. 3); (6) reviewer-driven extensions incl. Camelyon (Dev. 4).
All v7 analyses below are post hoc relative to (1) and are labelled as such; within v7 the order is fixed:
design choices are made on development splits only, then each test evaluation is run once.

T. Theory (no data): (T1) Prop. 2 restricted to gap-based plug-in scalar rules; "James–Stein-type".
 (T2) Oracle vs feasible separation: direction-wise risk for an arbitrary fixed orthonormal basis with peer
 covariance Sigma_P != Sigma (misalignment enters only via diag(U'Sigma_P U)). (T3) Offset-corrected risk
 including the covariance between local error and the estimated offset, and the resulting dependence-corrected
 weights (PrivFuse-DC). (T4) Feasible-weight excess-risk identity/bound in terms of relative errors of the
 variance components. (T5) Exact risk and selection bias of the implemented truncated ratio estimator
 (1-D quadrature), compared with the delta-method value.
S. Simulation (synthetic, factorial): anisotropy kappa in {1,5,20,100}; shift norm in {0,.05,.1,.2};
 shift-eigenvector angle in {0,45,90} deg; peer-covariance rotation in {0,45} deg; n in {4,16,64};
 N in {200,2000}; eps in {1,4,inf}; 300 Monte-Carlo reps per cell. Estimators: local, scalar plug-in
 (DP-aware/unaware), inverse-variance (no shift), oracle scalar, spectral feasible (LW / iso covariance),
 spectral with true covariance, oracle spectral, offset-corrected with and without dependence correction.
C. Covariance estimators on real data: iso, diagonal, LW, low-rank(r=8)+iso residual, "large-sample"
 covariance from the target's whole local pool (reference). Adaptive rule = choose iso when n_b <= n*, else LW,
 with n* chosen on the Fed-ISIC DEV split from {16, 32, 64, 128}; then frozen.
B. Baselines (real data): inverse-variance fusion, peer-similarity-weighted fusion (per-peer weights from
 noisy per-peer gaps), oracle scalar and oracle spectral weights (target test means; diagnostic ceilings only).
D. Sharing decision: label Y = 1[PrivFuse-variant bAcc > local LR bAcc] per (site, n_b, eps) cell (mean over
 reps). Pre-release score = Eq.(5)-based removable fraction weighted by local class mix; post-release score =
 estimated relative prototype-error reduction; logistic model on [score, log n_b] fitted on Fed-ISIC DEV
 cells only, threshold 0.5; evaluated once on Fed-ISIC test, Camelyon test and TCGA test (AUROC, Brier,
 accuracy of decision, regret vs oracle choice, harmful-sharing rate). Decision-augmented system:
 "PrivFuse-or-local": use PrivFuse when predicted beneficial else local LR.
M. Measured shift structure: per center, class-mean displacements to peer means (non-private, full train),
 R^2 of a common vector; correlate with the gain of offset correction.
E. Third dataset TCGA-CRC-DX (Zenodo 3832231, colour-normalised tiles, MSI vs MSS): institution = TCGA tissue
 source site (2 chars after "TCGA-"); keep sites with >= 3 patients; test = 30% of patients per site
 (>= 1); <= 300 tiles per patient; BiomedCLIP d=64; frozen v7 design; record-level DP; patient-clustered
 bootstrap; site-level sign-flip and mixed model.
K. Clinical: sensitivity at matched specificity (threshold set on the target's audit pool), patient-clustered
 CIs on Camelyon/TCGA. Communication: upload, download (aggregated bank vs individual packets), total.
S2 (added 13 Oct 2026 after a 20-rep simulation smoke cell, before any real-data v7 run): shift-allocation
 variants for direction-wise fusion: 'prop' (v6), 'own' (per-class positive part of the direction-wise gap
 excess), 'shared' (class-pooled empirical-Bayes shift profile diag(U' B_hat U), B_hat = mean_k(g_k g_k' -
 noise_k), scaled by each class's own total excess). Compared in the simulation and on the Fed-ISIC DEV split;
 the allocation used in v7-PrivFuse is chosen on DEV and frozen before the v7 test runs.

E-note (13 Oct 2026, before feature extraction): the Zenodo archive labels folders 'MSIH'/'nonMSIH' (not MSIMUT/MSS); the extractor reads these folder names. Tiles are JPEG.

### Deviation 5 (13 Oct 2026) — exploratory, motivated by the v7 external test results
After the v7 test runs showed that uncorrected pooling was competitive (Camelyon17) or best (TCGA), a diagnostic
measured the design effect of patient clustering on local class-mean error: median 48 (Camelyon17) and 27 (TCGA)
(scripts/v7_design_effect.py). Lemma 1 assumes i.i.d. records and therefore underestimates local error.
Specified now, before running it: "cluster-aware PrivFuse" replaces the local count n_k by an effective count
n_k / deff_k, where deff_k = (CR1 cluster-robust variance of the class mean over the site's own patients) /
(Lemma-1 i.i.d. variance), deff_k >= 1, computed from local data only (no extra release). Applied to the v6
design (LW, proportional) and to the frozen v7 design, on Camelyon17 and TCGA (Fed-ISIC has no patient IDs).
Bug check on a Camelyon17 development split (held-out training patients), then one test run.
Because the idea was prompted by test results on the same datasets, the outcome is EXPLORATORY and is reported as
hypothesis-generating; confirmation requires new data.
Deviation 5 outcome (13 Oct 2026): cluster-aware PrivFuse did not help (e.g. TCGA, all local data: 0.682 vs 0.702).
A further exploratory component diagnostic on TCGA (v6 runner, 5 reps, eps=1; results/v7/cluster/tcga_v6diag.csv)
showed that offset correction itself hurts there (offset-corrected peer prototypes 0.679-0.685 vs uncorrected
0.710-0.724), i.e. the common offset estimated from few patients injects patient-level noise. Reported as
exploratory diagnosis only.
