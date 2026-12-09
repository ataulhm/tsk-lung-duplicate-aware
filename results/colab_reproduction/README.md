# Independent reproduction on Google Colab

The complete pipeline (`colab/Paper1_Colab.ipynb` with `RUN_ALL = True`) was run on 8–9 December 2026 on Google Colab. Its environment differed from the one that produced the paper's results:

| | Paper (`results/main`, ...) | This run |
|---|---|---|
| Hardware | NVIDIA GeForce RTX 4050 Laptop GPU | NVIDIA Tesla T4 |
| OS | Windows 11 | Linux (Colab) |
| Python | 3.12.10 | 3.13.16 |
| PyTorch / CUDA | 2.15.0 / 13.2 | 2.14.1 / 13.0 |
| NumPy / pandas / SciPy | 2.5.4 / 3.1.2 / 1.18.1 | 2.4.6 / 2.2.3 / 1.16.3 |
| scikit-learn / SHAP | 1.9.1 / 0.54.1 | 1.9.1 / 0.54.1 |

(`environment.json` records this run's versions.)

## Result

`full_comparison_with_paper.csv` compares every result file of this run with the file of the same name under `results/` (fit times excluded):

- Tables 1–3 and Fig. 1 (duplicate audit, all metrics, bootstrap CIs, McNemar tests, 276-row sensitivity), Table 7 (early-stopping sensitivity, including the best epoch of every fold): identical.
- Table 4 (rule stability, SHAP comparison), Table 5 (consensus rule base), reliability data: differences below 1e-6.
- Table 6 (CT pairing control): differences of at most 0.00013 in per-seed scores, identical at four decimals in the summary.
- Out-of-fold predictions: every predicted label is identical in all runs; predicted probabilities differ by at most 0.0004.

No value reported in the paper changes. The out-of-fold prediction files (`oof_D1.json`, `oof_D2.json`, 3.8 MB together) and the regenerated Fig. 1 are not stored here; the comparison above was made with them.
