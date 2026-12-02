"""Does CT+clinical fusion help, or does it only work because images were chosen by label?

Clinical: 1000 rows (cancer patient data sets.csv). Images: 1000 CT slices already renamed to P1..P1000
so that Low->Normal, Medium->Benign, High->Malignant. Image features = cached frozen DenseNet121 (1024-d).

Conditions (all StratifiedGroupKFold 5 folds x seeds 42/43/44; PCA-64 + scaler fitted on train fold only)
  clin_only          : clinical features only
  img_only_label     : image features only, label-based pairing
  fused_label        : clinical + image, label-based pairing (original pipeline)
  fused_random       : clinical + image, images assigned to patients at random (ignores label)
  fused_label_strict : label-based pairing, groups also join near-duplicate images (cosine > 0.99)
usage: python3 ct_pairing_control.py OUTDIR
"""
import os, sys, json
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_cv_experiments import TSK, fit_keras, softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from scipy.sparse.csgraph import connected_components

ROOT = os.environ.get("PAIRING_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "pairing"))
OUT = sys.argv[1]; os.makedirs(OUT, exist_ok=True)
d = pd.read_csv(os.path.join(os.environ.get("DATA_DIR", os.path.join(ROOT, "..")), "cancer patient data sets.csv"))
feats = [c for c in d.columns if c not in ("index", "Patient Id", "Lebel")]
Xc = d[feats].values.astype(np.float32)
y = d["Lebel"].map({"Low": 0, "Medium": 1, "High": 2}).values.astype(np.int32)
g_clin = pd.factorize(d[feats].astype(str).agg("|".join, axis=1))[0]

F = np.load(f"{ROOT}/cv_cnn_features.npy")
names = [os.path.splitext(l.strip().split("\\")[-1])[0] for l in open(f"{ROOT}/cv_cnn_feature_paths.txt") if l.strip()]
pos = {n: i for i, n in enumerate(names)}
Xi_label = F[[pos[p] for p in d["Patient Id"]]]          # image whose file name = this patient's id
rng = np.random.default_rng(0)
Xi_random = Xi_label[rng.permutation(len(y))]               # same images, assigned ignoring the label

# strict groups: clinical signature OR near-duplicate image (cos > 0.99) -> connected components
Fn = Xi_label / np.linalg.norm(Xi_label, axis=1, keepdims=True); S = Fn @ Fn.T
A = (S > 0.99) | (g_clin[:, None] == g_clin[None, :])
n_strict, g_strict = connected_components(A, directed=False)

conds = {
    "clin_only": (Xc, None, g_clin),
    "img_only_label": (None, Xi_label, g_clin),
    "fused_label": (Xc, Xi_label, g_clin),
    "fused_random": (Xc, Xi_random, g_clin),
    "fused_label_strict": (Xc, Xi_label, g_strict),
}
rows = []
for cname, (C_, I_, grp) in conds.items():
    for seed in (42, 43, 44):
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        P = {"TSK-R8": np.zeros((len(y), 3)), "LogReg": np.zeros((len(y), 3))}
        for tr, te in cv.split(Xc, y, grp):
            parts_tr, parts_te = [], []
            if I_ is not None:
                isc = StandardScaler().fit(I_[tr]); pca = PCA(64, random_state=seed).fit(isc.transform(I_[tr]))
                parts_tr.append(pca.transform(isc.transform(I_[tr]))); parts_te.append(pca.transform(isc.transform(I_[te])))
            if C_ is not None:
                parts_tr.append(C_[tr]); parts_te.append(C_[te])
            Xtr, Xte = np.hstack(parts_tr), np.hstack(parts_te)
            sc = StandardScaler().fit(Xtr); Xtr, Xte = sc.transform(Xtr).astype(np.float32), sc.transform(Xte).astype(np.float32)
            P["LogReg"][te] = LogisticRegression(max_iter=3000).fit(Xtr, y[tr]).predict_proba(Xte)
            km = fit_keras(TSK(8, Xtr.shape[1], 3), Xtr, y[tr], seed, groups=grp[tr])
            P["TSK-R8"][te] = softmax(km.predict(Xte, verbose=0))
        for m, Pm in P.items():
            p = Pm.argmax(1)
            rows.append(dict(condition=cname, model=m, seed=seed, acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro"),
                             auc=roc_auc_score(y, Pm, multi_class="ovr")))
            print(rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(f"{OUT}/pairing_runs.csv", index=False)

r = pd.DataFrame(rows)
s = r.groupby(["condition", "model"])[["acc", "f1", "auc"]].agg(["mean", "std"]).round(4)
s.to_csv(f"{OUT}/pairing_summary.csv")
json.dump({"n_clin_groups": int(g_clin.max() + 1), "n_strict_groups": int(n_strict),
           "near_dup_image_pairs": int(((S > 0.99).sum() - len(y)) / 2)}, open(f"{OUT}/pairing_meta.json", "w"))
print(s.to_string())
