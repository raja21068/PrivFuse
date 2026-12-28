# V11 external validation plan (frozen before any TCGA-STAD tile was read)

Frozen: 2026-10-13, during the download of the archives (no archive opened). The SHA-256 hashes of every script and
source file used are listed in `V11_FROZEN_HASHES.txt` (same folder). Any change after freezing is a deviation and
must be logged in the "Deviations" section at the end, with its reason, before results are interpreted.

## 1. Purpose
Test, on patients and an organ never used during method development, the two conclusions of the KBS manuscript:
(a) one-shot private prototype sharing with shift-aware fusion improves on local learning for small local samples;
(b) a hierarchical scalar shrinkage with common-mode offset correction (EB-Shrink+OC) performs as well as PrivFuse.

## 2. Cohort
- Source: Zenodo record 10.5281/zenodo.2530835 (CC BY 4.0), archives STAD_TRAIN_MSIMUT.zip, STAD_TRAIN_MSS.zip,
  STAD_TEST_MSIMUT.zip, STAD_TEST_MSS.zip (MD5 verified against the record). The CRC archives of the same record
  are NOT used (they overlap the TCGA-CRC-DX development/test patients).
- Task: tile-level classification MSIMUT (MSI or highly mutated; label 1) vs MSS (label 0), gastric adenocarcinoma.
- Institution = TCGA tissue-source site (two characters after `TCGA-`); patient = `TCGA-XX-YYYY`.
- Pre-processing exactly as for TCGA-CRC-DX (`scripts/v11_extract_stad.py`): the record's train/test tiles are
  pooled and re-split by us; sites with >= 3 patients; per site 30% of patients (>= 1) are test patients
  (seed 20261013); at most 300 tiles per patient; frozen BiomedCLIP features; public random projection to d = 64.
- If a patient carries both labels, extraction aborts (no silent fix).

## 3. Methods (frozen code, no tuning)
Local LR, Local LDA, DPPL, FedProto-DP, Global-DP (`v6_run_experiments.py`); Scalar-Shrink, Peer-Weight
(`v7_run.py --frozen ../results/v7/frozen_design.json --pos-class 1`); DP-FedAvg+FT (`v6_extended.py --fed`);
PrivFuse = primary v6 design `privfuse_oc` (Ledoit-Wolf, proportional allocation, offset correction, noise calibration);
EB-Shrink and EB-Shrink+OC (`kbs_eb_baseline.py`). All with TRUSTFED_K=2, d = 64, delta = 1e-5, 20 runs.
Primary setting: epsilon = 1, n_b in {16, 64}. Secondary: noise-calibration arms over epsilon in {0.25,...,8}
(`kbs_nc_budget.py`) and patient-level predictions (`v11_patient_level.py`).

## 4. Endpoints
- Primary endpoint: tile-level balanced accuracy (BACC), averaged over the institutions whose test set contains both
  classes ("two-class sites"). Fallback, decided now: if fewer than 5 such institutions exist, the primary endpoint is
  BACC over all institutions.
- Secondary: MCC on the same institutions; BACC over all institutions; institution-level negative transfer
  relative to Local LR; noise-calibration effect by epsilon; patient-level BACC (patient predicted MSIMUT if the
  mean tile probability is >= 0.5) on two-class institutions.

## 5. Hypotheses and decision rules (unit of inference = institution)
Delta_c = mean over the 20 runs of the per-institution BACC difference (percentage points).
95% CI: bootstrap over institutions (10,000 draws). p: exact two-sided sign-flip test over institutions
(Monte Carlo, 100,000 flips, if more than 20 institutions).
- H1 (confirmatory): PrivFuse - Local LR > 0 at n_b = 16.
- H2 (confirmatory): PrivFuse - Local LR > 0 at n_b = 64.
  H1 and H2 are Holm-adjusted; "supported" = adjusted p < 0.05 and positive mean.
- H3 (confirmatory, non-inferiority): EB-Shrink+OC - PrivFuse has a 95% CI lower bound > -1.0 pp, at n_b = 16 and 64.
- H4 (secondary): EB-Shrink+OC - EB-Shrink > 0 (offset correction), at n_b = 16 and 64.
All other results are descriptive. The analysis is `scripts/v11_analysis.py`, run unchanged.

## 6. Reporting commitments
- All hypotheses are reported whatever their outcome, in the main manuscript, with this plan cited.
- No method, hyperparameter, endpoint or institution filter is changed after the features are extracted.
- The code check of the full pipeline was run on the already-analysed TCGA-CRC-DX results
  (`results/v11_codecheck/`) before freezing; it reproduced the stored numbers exactly.

## 7. Known limitations (stated in advance)
- TCGA tissue-source sites may share institutions with TCGA-CRC-DX sites, but patients and organ differ.
- MSIMUT includes highly mutated tumours, so the label differs slightly from MSI-high in TCGA-CRC-DX.
- The record's training archives were class-balanced by undersampling MSS tiles; per-patient tile counts therefore
  differ between the record's train and test patients. Our 300-tile cap and re-split are applied after pooling.

## Deviations
- **D1 (2026-10-13T22:13:18+08:00; after the cohort inventory, before any feature or outcome was computed).** The inventory gives
  12 sites (>= 3 patients), 273 patients, 62,741 tiles; exactly 5 sites (BR, CG, F1, HU, VQ) have both classes in their
  test set, so the primary endpoint uses these 5 institutions (the fallback rule is not triggered). With 5 institutions
  the exact two-sided sign-flip test cannot give p < 0.0625 (= 2/32), so H1 and H2 cannot meet the frozen "supported"
  rule whatever the effect size. This is a power limitation of the design that we did not anticipate. The frozen
  analysis is run unchanged and reported as specified; in addition, the bootstrap intervals and the direction and
  consistency of the institution-level differences will be reported as the evidential summary, and the result will be
  described as underpowered rather than as a failed hypothesis. No other change is made.
