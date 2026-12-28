<h1 align="center">PrivFuse</h1>

<p align="center">
  <b>One-shot private prototype sharing in federated medical imaging: benefits and limits</b><br>
  Rajesh Kumar, Nikesh Lagun, Waqar Ali, Yong Tang
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MIT-blue.svg" alt="MIT license"></a>
  <img src="https://img.shields.io/badge/python-3.10-blue.svg" alt="Python 3.10">
  <img src="https://img.shields.io/badge/communication-1%20round-green.svg" alt="One communication round">
  <img src="https://img.shields.io/badge/privacy-(%CE%B5%2C%CE%B4)--DP-green.svg" alt="Differential privacy">
</p>

<p align="center">
  <a href="#installation">Installation</a> •
  <a href="#quick-start">Quick start</a> •
  <a href="#results">Results</a> •
  <a href="#reproducing-the-results">Reproducing</a> •
  <a href="#datasets">Datasets</a> •
  <a href="#citation">Citation</a>
</p>

Medical institutions can help each other without sharing images. Each institution sends the mean feature vector of every class (a *prototype*) only once, protected by differential privacy. This repository contains the code and the stored results that show **when this sharing helps an institution, and when it does not**.

- **One round, no training.** Fusion needs a single exchange of 8.1 KiB per institution and a few milliseconds of computation.
- **Private.** Every released packet satisfies record-level (ε, δ)-differential privacy.
- **Two fusion rules.** `EB-Shrink` (default) uses one weight per class, and `PrivFuse` uses one weight per feature direction.
- **Reproducible.** One command checks all files, runs the tests and recomputes the result tables.

## How it works

```mermaid
flowchart LR
    A["Peer institutions<br/>images → frozen encoder → features"] --> B["Class sums and counts<br/>+ Gaussian noise"]
    B -- "one upload" --> C["Server<br/>adds the packets"]
    C -- "private prototypes" --> D["Target institution<br/>offset correction + fusion<br/>with its own few samples"]
    D --> E["LDA classifier"]
```

## Installation

```bash
git clone https://github.com/raja21068/PrivFuse.git
cd PrivFuse
pip install -r requirements.txt
```

Python 3.10 was used. A GPU is needed only for extracting image features again.

## Quick start

Run the small example on synthetic data (a few seconds):

```bash
python example.py
```

```text
local prototypes: balanced accuracy 81.0%
fused prototypes: balanced accuracy 96.6%
```

The core of [`example.py`](example.py) has two steps. These numbers only illustrate the code. The results on medical images are given below.

```python
# each peer releases one noisy packet
sigma  = analytic_gaussian_sigma(epsilon=1.0, delta=1e-5)
packet = sum(release_packet(x, y, K, sigma, rng) for x, y in peers)

# the target fuses its own prototypes with the private peer prototypes
fused = eb_protos(x, y, counts, packet, V, d, evals, oc=True)
```

## Results

Balanced accuracy (%) with 16 local samples at ε = 1 and δ = 10⁻⁵, averaged over institutions and 20 runs. Global models use the packets of the peers only.

| Method | Fed-ISIC2019<br>(6 sites) | Camelyon17<br>(5 sites) | TCGA-CRC-DX<br>(10 sites) |
|:--|:-:|:-:|:-:|
| Local LR (no sharing) | 28.60 | 80.53 | 50.05 |
| Local LDA (no sharing) | 27.08 | 81.64 | 50.94 |
| DPPL | 30.15 | 86.25 | **62.16** |
| Global-DP | 27.31 | 88.02 | 58.33 |
| DP Gaussian head | 28.30 | **89.31** | 61.57 |
| EB-Shrink+OC (ours) | **31.58** | 87.43 | 57.35 |
| PrivFuse (ours) | 31.47 | 87.45 | 56.82 |

**Main findings**

- Sharing helps most when an institution has few labeled samples, and the gain becomes smaller as local data increase.
- Fusion is preferable when institutions differ strongly (dermoscopy). Global private models are better for predicting microsatellite instability.
- A simple weight per class is sufficient. Direction-wise weights give no further benefit.
- On the external cohort (TCGA-STAD), no statistically significant gain was observed. Every method harmed some institutions, so a shared model should be compared to a local model before use.

All tables are in [`04_Outputs/tables`](04_Outputs/tables).

## Reproducing the results

**From the stored results** (no images, no GPU):

```bash
python check_package.py --quick   # about 2 minutes
python check_package.py           # about 17 minutes, all analyses
```

The script compares all files with their SHA-256 values, runs the 57 automated tests, recomputes the analyses in a temporary copy and compares them with the stored files.

**From the images:** download the [datasets](#datasets), install `requirements-data.txt`, extract the features, and run the experiments from inside `02_Code`.

<details>
<summary><b>Scripts for each result</b></summary>

<br>

| Result | Experiment | Analysis |
|:--|:--|:--|
| Main tables | `v6_run_experiments.py`, `v6_extended.py`, `v7_run.py`, `kbs_eb_baseline.py`, `run_r1.sh`, `run_r1_loo.sh` | `kbs_summary_table.py`, `r1_tables.py` |
| Result figures | same | `r1_figures.py 4 5 6 7 8`, `r1_supp_figs.py` |
| Additional tables | same | `v6_analyze*.py`, `v7_analyze_*.py`, `v8_attribution.py`, `kbs_*.py`, then `r1_supp_format.py` |
| Simulation | `v7_simulation.py` | `v7_analyze_sim.py` |
| External validation | `run_v11.sh` | `v11_analysis.py`, `kbs_v11_report.py` |

All scripts are run from inside `02_Code` with `src` on the Python path, for example `PYTHONPATH=src python scripts/r1_tables.py`.

These scripts need the image features and are not part of `check_package.py`: `v6_forecast_planning.py`, `v6_mia.py`, `v7_design_effect.py`, `v7_shift_structure.py`, `kbs_proto_error.py`, `kbs_offset_reliability.py`, `kbs_fig_tsne.py`. Their results are stored. Features extracted on other hardware may differ in the last digits.

</details>

<details>
<summary><b>Version names in the files</b></summary>

<br>

| Name | Content |
|:--|:--|
| `v5` | Earlier design, kept as a baseline |
| `v6` | PrivFuse and the main evaluation |
| `v7` | Simulation and the adaptive variant |
| `v11` | External validation on TCGA-STAD |
| `kbs` | Additional analyses |
| `r1` | Experiments of the revision |

</details>

## Repository structure

```text
PrivFuse
├── example.py              small example on synthetic data
├── check_package.py        checks files, tests and results
├── 02_Code
│   ├── src                 the methods
│   ├── scripts             feature extraction, experiments, analyses
│   ├── tests               automated tests
│   └── features            labels and splits (no images, no image features)
├── 03_Evidence/protocol    analysis plans and their hash values
└── 04_Outputs
    ├── results             stored results of all experiments
    └── tables              result tables in LaTeX format
```

## Datasets

The images are not included. Please download them from the original sources.

| Dataset | Task | Source | Licence | Extraction script |
|:--|:--|:--|:--|:--|
| Fed-ISIC2019 | 8 skin lesion types | [Hugging Face](https://huggingface.co/datasets/flwrlabs/fed-isic2019) | CC-BY-NC-4.0 | `v6_extract_features.py` |
| Camelyon17-WILDS | Tumor or normal tissue | [Hugging Face](https://huggingface.co/datasets/wltjr1007/Camelyon17-WILDS) | see source | `v6_extract_camelyon.py` |
| TCGA-CRC-DX | Microsatellite instability | [Zenodo](https://doi.org/10.5281/zenodo.3832231) | CC-BY-4.0 | `v7_extract_tcga.py` |
| TCGA-STAD | Microsatellite instability | [Zenodo](https://doi.org/10.5281/zenodo.2530835) | CC-BY-4.0 | `v11_extract_stad.py` |

The dataset revisions and the hash values of the source files are stored in the field `meta` of each file in `02_Code/features`. CLIP features are extracted with `v6_extract_features.py` and `r1_extract_clip.py`.

## Analysis plans

The plans of the main evaluation, the external validation and the revision are in [`03_Evidence/protocol`](03_Evidence/protocol), together with their deviations. They are internal documents with time stamps and not external preregistrations. The folders `frozen_v11` and `frozen_r1` contain the files as they were frozen before the experiments, and `check_package.py` verifies their hash values.

<details>
<summary><b>Differences from the original project files</b></summary>

<br>

Folder names of the authors' computer were removed from three configuration files and from `run_v11.sh`. The scripts write tables and figures to `04_Outputs`. Two scripts that wrote manuscript text were left out, and their tables are stored in `04_Outputs/tables` (`stad.tex`, `offset.tex`). Log files, test runs and superseded partial results are not included. Deviation D1 was added to the external validation plan before any result was computed, so the current file has the hash value in `V11_FROZEN_HASHES_ADDENDUM.txt`.

</details>

## Citation

The paper is under review. Until it is published, please cite:

```bibtex
@unpublished{kumar2026privfuse,
  title  = {One-Shot Private Prototype Sharing in Federated Medical Imaging: Benefits and Limits},
  author = {Kumar, Rajesh and Lagun, Nikesh and Ali, Waqar and Tang, Yong},
  year   = {2026},
  note   = {Under review}
}
```

## License

The code is released under the [MIT License](LICENSE). The label files in `02_Code/features` are derived from the datasets above and remain under the licences of these datasets, which exclude commercial use in the case of Fed-ISIC2019.

> **Note:** This is research code. It is not a medical device, and the noise generator of the experiments is not suitable for a real private release.
