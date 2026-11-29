# Data

The datasets are not redistributed here. Download them from Kaggle and place them in this folder with these exact names:

| File name expected here | Source |
|---|---|
| `cancer patient data sets.csv` | https://www.kaggle.com/datasets/thedevastator/cancer-patients-and-air-pollution-a-new-link (1,000 rows) |
| `survey lung cancer.csv` | https://www.kaggle.com/datasets/mysarahmadbhat/lung-cancer (309 rows) |

Only the pairing control (`src/ct_pairing_control.py`, Section 3.9 of the paper) needs image features. Put them in `data/pairing/`:
- `cv_cnn_features.npy`: frozen DenseNet121 features (1000 x 1024), one row per image.
- `cv_cnn_feature_paths.txt`: one image path per line, in the same order. The file names must match the clinical `Patient Id` (P1 ... P1000).

The images come from the IQ-OTH/NCCD dataset (https://doi.org/10.17632/bhmdr45bh2.4).

You can point the scripts to another folder with the environment variables `DATA_DIR` and `PAIRING_DIR`.
