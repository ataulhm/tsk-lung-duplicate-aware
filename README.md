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
```
pip install -r requirements.txt
```
Put the data in `data/` as described in `data/README.md`.

## Reproduce
```
cd src
python run_cv_experiments.py D1 ../results/main      # naive vs grouped CV, out-of-fold probabilities
python run_cv_experiments.py D2 ../results/main
python summarize_results.py ../results/main     # summary tables, bootstrap CIs, McNemar, reliability data
python rule_stability_shap.py D1 ../results/main    # rule stability over 10 seeds + SHAP comparison
python rule_stability_shap.py D2 ../results/main
python rule_stability_shap.py D1 ../results/main 8  # same analysis with 8 rules -> rules_D1_R8.json
python rule_stability_shap.py D2 ../results/main 8
python consensus_rules.py D1 ../results/consensus
python consensus_rules.py D2 ../results/consensus
python ct_pairing_control.py ../results/pairing      # needs data/pairing (see data/README.md)
```
Seeds are fixed (42-44 for the CV splits, 42-71 for the rule experiments). On a 2-core CPU the full run takes several hours, mostly because of the TSK models on D1.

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
| `results/pairing/` | CT pairing control (`pairing_runs.csv` per seed, `pairing_summary.csv` mean and sample SD) |

## Where each result in the paper comes from
| Paper | File |
|---|---|
| Table 1 (duplicate audit) | `results/main/meta_D*.json` |
| Fig. 1 (naive vs grouped accuracy) | `results/main/summary_metrics.csv` |
| Table 2 (grouped CV) | `results/main/summary_metrics.csv` |
| Table 3 (unique records, 95% CIs) and McNemar tests | `results/main/bootstrap_ci.csv`, `results/main/mcnemar_tests.csv` |
| Table 4 (rules), rule stability (4 and 8 rules), SHAP comparison | `results/main/rules_D*.json`, `rules_D*_R8.json` |
| Table 5 (consensus rule base) | `results/consensus/consensus_D*.json` |
| Table 6 (CT pairing control) | `results/pairing/pairing_runs.csv` |

Values in the paper are rounded from full precision; recompute from the per-seed files rather than from the 4-decimal summaries if you need the third decimal.

## Software
The results in the paper were produced with Python 3.12.10 on Windows 11 (TensorFlow 2.21.0, scikit-learn 1.9.0, NumPy 2.5.1, pandas 3.0.3, SciPy 1.18.0, SHAP 0.54.1; pinned in `requirements.txt`). A rerun on Linux with Python 3.13 gave identical metrics to three decimals. A full run took about 3 hours on a 12-core laptop CPU.

## Citation
The accompanying manuscript is under review. Until it is published, please cite this repository (see `CITATION.cff`):

Mandal AH, Chakraborty S (2026) tsk-lung-duplicate-aware: code and results for duplicate-aware evaluation of an interpretable TSK neuro-fuzzy classifier for lung cancer risk prediction. https://github.com/ataulhm/tsk-lung-duplicate-aware

## License
The code is released under the MIT License. The datasets keep their original licences.
