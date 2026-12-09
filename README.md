# Duplicate-aware evaluation of an interpretable TSK neuro-fuzzy classifier for lung cancer risk

This repository holds the code and results for the paper "Duplicate-aware evaluation of an interpretable TSK neuro-fuzzy classifier for lung cancer risk prediction from clinical data" (A. H. Mandal, S. Chakraborty).

## What it does
- Audits two public lung cancer datasets for records with identical predictor values ("predictor profiles"; labels are not compared, so one D2 profile holds two records with opposite labels):
  - D1: 848 of 1,000 records are duplicates.
  - D2: 34 of 309 records are duplicates.
- Compares naive stratified 5-fold CV with grouped CV, where identical records never cross folds. Nine models are compared:
  - LogReg, DT, RF, SVM, MLP;
  - first-order TSK with 4, 8 and 16 rules;
  - grid-partition ANFIS.
- Reports:
  - accuracy, macro-F1, AUC, Brier score and ECE;
  - bootstrap CIs and McNemar tests on unique records;
  - rule stability across seeds;
  - SHAP comparison;
  - a consensus rule base;
  - a control experiment on pairing clinical records with unrelated CT images.

## Setup
The paper's results were produced with PyTorch (default backend). Install PyTorch first, with the CUDA build for your GPU from https://pytorch.org/get-started/locally/ (CPU-only gives identical results), then:
```
pip install -r requirements.txt
```
Put the data in `data/` as described in `data/README.md`. To check that PyTorch sees the GPU: `cd src && python check_torch.py`.

## Run on Google Colab
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ataulhm/tsk-lung-duplicate-aware/blob/main/colab/Paper1_Colab.ipynb)

`colab/Paper1_Colab.ipynb` runs the experiments on a Colab GPU with Colab's own PyTorch, pins scikit-learn 1.9.1 and SHAP 0.54.1, takes the two CSV files from `MyDrive/Paper1_Colab/data/` (or asks you to upload them), and compares the results with the paper's run (`comparison_with_paper.csv`). An independent run of the full pipeline on a Colab Tesla T4 (Linux, Python 3.13, PyTorch 2.14.1, CUDA 13.0) reproduced every predicted label and every value in Tables 1–7 of the paper; predicted probabilities differed by at most 0.0004. That run's results and a file-by-file comparison are in `results/colab_reproduction/`.

## Reproduce
On Windows, `./run_all_torch.ps1` runs everything (add `-Device cpu` to force the CPU; output in `results_torch/`). Step by step:
```
cd src
python duplicate_audit.py ../results/main            # Table 1 counts -> duplicate_audit.json
python run_cv_experiments.py D1 ../results/main      # naive vs grouped CV, out-of-fold probabilities
python run_cv_experiments.py D2 ../results/main
python summarize_results.py ../results/main     # summary tables, bootstrap CIs, McNemar (Holm), reliability data,
                                                #   276-row sensitivity -> unique_record_sensitivity.csv
python make_figure1.py ../results/main ../figures   # Fig. 1 (PNG 300 dpi, TIFF 600 dpi, EPS)
python es_sensitivity.py D1 ../results/es_sensitivity   # early stopping: group-aware split vs fixed 150 epochs
python es_sensitivity.py D2 ../results/es_sensitivity
python rule_stability_shap.py D1 ../results/main    # rule stability over 10 seeds + SHAP comparison
python rule_stability_shap.py D2 ../results/main
python rule_stability_shap.py D1 ../results/main 8  # same analysis with 8 rules -> rules_D1_R8.json
python rule_stability_shap.py D2 ../results/main 8
python consensus_rules.py D1 ../results/consensus
python consensus_rules.py D2 ../results/consensus
python ct_pairing_control.py ../results/pairing      # needs data/pairing (see data/README.md)
```
Seeds are fixed (42-44 for the CV splits, 42-71 for the rule experiments). `NF_DEVICE=cpu|cuda` chooses the device; CPU and GPU runs give identical predictions.

Early stopping follows the evaluation protocol: under grouped CV the 15% validation part of each training fold is a `GroupShuffleSplit` over predictor profiles, under naive CV it is a random split of records. (An earlier version used Keras `validation_split`, i.e. the last 15% of rows; on D1 about 97% of those validation rows had an exact duplicate in the fitting part, so early stopping never triggered. `es_sensitivity.py` documents this.) The stability and consensus experiments train on unique records only, where the row-order split cannot leak. With PyTorch the main CV runs take a few minutes per dataset.

## Backends: PyTorch (default) and TensorFlow

The TSK and ANFIS-grid4 models exist in two equivalent implementations: `src/nf_torch.py` (PyTorch, the default, which produced every number in the paper) and `src/nf_tf.py` (TensorFlow/Keras, the earlier implementation, selected with `NF_BACKEND=tf` after `pip install -r requirements-tensorflow.txt`). Both use the same layers, initialisers, Adam settings (lr 0.01, eps 1e-7), batch size, epoch limit, validation splits and early-stopping rule (patience 15, best weights restored). The scikit-learn baselines do not depend on the backend.

The two frameworks draw different random numbers, so their results are not digit-for-digit equal. Across all models, both protocols and three seeds, the TSK and ANFIS accuracies of the two backends differed by at most 1.5 points, in both directions, within seed-to-seed variation; the conclusions are the same. The TensorFlow result files remain in this repository's history (the commits before 8 December 2026).

## Results files
| Folder | Contents |
|---|---|
| `results/main/summary_metrics.csv` | All metrics, mean and sample SD (n − 1) over the three seeds, both protocols |
| `results/main/bootstrap_ci.csv` | 95% bootstrap CIs on unique records |
| `results/main/mcnemar_tests.csv` | McNemar tests, TSK-R8 vs each model (raw and Holm-adjusted p, min/max over seeds) |
| `results/main/rules_D*.json`, `rules_D*_R8.json` | Rule stability (4 and 8 rules), SHAP vs TSK importance, readable rules |
| `results/consensus/` | Consensus rule base: CV accuracy, stability, rules |
| `results/main/reliability.json` | Reliability-curve data (grouped CV, seed-averaged) |
| `results/main/oof_D*.json`, `meta_D*.json` | Out-of-fold probabilities, labels, duplicate groups and fit times |
| `results/main/duplicate_audit.json` | Duplicate audit: profiles, features-only vs whole-row duplicates, conflicting labels, effect of ID columns |
| `results/main/unique_record_sensitivity.csv` | D2 unique-record accuracy with 275 profiles vs 276 distinct rows |
| `results/es_sensitivity/` | Early-stopping sensitivity (`es_sensitivity_D*.csv` per seed, `es_folds_D*.csv` best epoch per fold) |
| `figures/` | Fig. 1 files |
| `results/pairing/` | CT pairing control (`pairing_runs.csv` per seed, `pairing_summary.csv` mean and sample SD) |
| `results/colab_reproduction/` | Independent re-run on Google Colab (Tesla T4) and its file-by-file comparison with the results above |

## Where each result in the paper comes from
| Paper | File |
|---|---|
| Table 1 (duplicate audit) | `results/main/duplicate_audit.json` |
| Fig. 1 (naive vs grouped accuracy) | `results/main/summary_metrics.csv` via `make_figure1.py` |
| Table 2 (grouped CV) | `results/main/summary_metrics.csv` |
| Table 3 (unique records, 95% CIs) and McNemar tests | `results/main/bootstrap_ci.csv`, `results/main/mcnemar_tests.csv` |
| Table 4 (rules), rule stability (4 and 8 rules), SHAP comparison | `results/main/rules_D*.json`, `rules_D*_R8.json` |
| Table 5 (consensus rule base) | `results/consensus/consensus_D*.json` |
| Table 6 (CT pairing control) | `results/pairing/pairing_runs.csv` |
| Table 7 (early-stopping sensitivity) | `results/es_sensitivity/` |
| D2 276-row sensitivity (Section 4.3) | `results/main/unique_record_sensitivity.csv` |

Values in the paper are rounded from full precision; recompute from the per-seed files rather than from the 4-decimal summaries if you need the third decimal.

## Software
The results in the paper were produced on Windows 11 with Python 3.12.10, PyTorch 2.15.0 (CUDA 13.2, NVIDIA GeForce RTX 4050 Laptop GPU), scikit-learn 1.9.1, NumPy 2.5.4, pandas 3.1.2, SciPy 1.18.1, SHAP 0.54.1 and Matplotlib 3.11.2 (pinned in `requirements.txt`). The CT pairing control was run with the same code on a Linux CPU; CPU and GPU runs give identical predictions. A full re-run on Google Colab (Tesla T4, Linux, Python 3.13.16, PyTorch 2.14.1, CUDA 13.0, NumPy 2.4.6, pandas 2.2.3, SciPy 1.16.3) reproduced every result (see `results/colab_reproduction/`).

## Citation
The accompanying manuscript is under review. Until it is published, please cite this repository (see `CITATION.cff`):

Mandal AH, Chakraborty S (2026) tsk-lung-duplicate-aware: code and results for duplicate-aware evaluation of an interpretable TSK neuro-fuzzy classifier for lung cancer risk prediction. https://github.com/ataulhm/tsk-lung-duplicate-aware

## License
The code is released under the MIT License. The datasets keep their original licences.
