"""Naive vs duplicate-aware CV on two clinical lung-cancer datasets.

D1 = 'cancer patient data sets.csv' (1000 rows, 23 features, 3 classes)
D2 = 'survey lung cancer.csv' (309 rows, 15 features, 2 classes)
Protocols: naive (StratifiedKFold) vs grouped (StratifiedGroupKFold, group = identical feature vector)
Seeds 42/43/44 x 5 folds. Saves out-of-fold probabilities for calibration and bootstrap analysis.
usage: python3 run_cv_experiments.py D1|D2 OUTDIR
Backend for TSK/ANFIS: NF_BACKEND=torch (default, paper results) or NF_BACKEND=tf (earlier TensorFlow implementation)
"""
import json, sys, os, time, warnings
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif

# scikit-learn 1.9 deprecates SVC(probability=True) (removed in 1.11). We keep it so the SVM baseline stays
# identical to the paper; scikit-learn is pinned below 1.11 in the requirements.
warnings.filterwarnings("ignore", message=".*`probability` parameter was deprecated.*", category=FutureWarning)

DATA = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
D1 = os.path.join(DATA, "cancer patient data sets.csv")
D2 = os.path.join(DATA, "survey lung cancer.csv")


def load(name):
    if name == "D1":
        d = pd.read_csv(D1)
        f = [c for c in d.columns if c not in ("index", "Patient Id", "Lebel")]
        X = d[f].values.astype(np.float32)
        y = d["Lebel"].map({"Low": 0, "Medium": 1, "High": 2}).values
    else:
        d = pd.read_csv(D2)
        d.columns = [c.strip() for c in d.columns]
        d["GENDER"] = (d["GENDER"] == "M").astype(int)
        f = [c for c in d.columns if c != "LUNG_CANCER"]
        X = d[f].values.astype(np.float32)
        y = (d["LUNG_CANCER"] == "YES").astype(int).values
    groups = pd.factorize(pd.DataFrame(X).astype(str).agg("|".join, axis=1))[0]
    return X, y.astype(np.int32), groups, f


BACKEND = os.environ.get("NF_BACKEND", "torch").lower()   # "torch" (paper results, default) or "tf" (earlier implementation)
if BACKEND == "torch":
    from nf_torch import TSK, ANFISGrid, fit_keras
else:
    from nf_tf import TSK, ANFISGrid, fit_keras


def softmax(z):
    z = z - z.max(1, keepdims=True); e = np.exp(z); return e / e.sum(1, keepdims=True)


def run(name, out):
    os.makedirs(out, exist_ok=True)
    X, y, groups, feats = load(name)
    C = len(np.unique(y)); N = len(y)
    sk = ["LogReg", "DT", "RF", "SVM", "MLP"]
    allm = sk + ["TSK-R4", "TSK-R8", "TSK-R16", "ANFIS-grid4"]
    oof = {}  # key proto|seed|model -> (N,C) probs
    times = {m: [] for m in allm}
    for proto in ("naive", "grouped"):
        for seed in (42, 43, 44):
            cv = StratifiedKFold(5, shuffle=True, random_state=seed) if proto == "naive" else StratifiedGroupKFold(5, shuffle=True, random_state=seed)
            P = {m: np.zeros((N, C), np.float32) for m in allm}
            fold_ids = np.zeros(N, int)
            # StratifiedKFold ignores groups, so pass them only to the grouped splitter (same folds either way)
            splits = cv.split(X, y, groups) if proto == "grouped" else cv.split(X, y)
            for k, (tr, te) in enumerate(splits):
                fold_ids[te] = k
                sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
                es_groups = groups[tr] if proto == "grouped" else np.arange(len(tr))  # early-stopping split follows the protocol
                mods = {"LogReg": LogisticRegression(max_iter=2000),
                        "DT": DecisionTreeClassifier(max_depth=4, random_state=seed),
                        "RF": RandomForestClassifier(300, random_state=seed, n_jobs=2),
                        "SVM": SVC(probability=True, random_state=seed),
                        "MLP": MLPClassifier((64, 32), max_iter=1000, random_state=seed)}
                for m, clf in mods.items():
                    t = time.time(); clf.fit(Xtr, y[tr]); P[m][te] = clf.predict_proba(Xte); times[m].append(time.time() - t)
                for R in (4, 8, 16):
                    t = time.time(); km = fit_keras(TSK(R, Xtr.shape[1], C), Xtr, y[tr], seed, groups=es_groups)
                    P[f"TSK-R{R}"][te] = softmax(km.predict(Xte, verbose=0)); times[f"TSK-R{R}"].append(time.time() - t)
                mi = mutual_info_classif(Xtr, y[tr], random_state=seed); top = np.argsort(-mi)[:4]
                t = time.time(); km = fit_keras(ANFISGrid(4, C), Xtr[:, top], y[tr], seed, groups=es_groups)
                P["ANFIS-grid4"][te] = softmax(km.predict(Xte[:, top], verbose=0)); times["ANFIS-grid4"].append(time.time() - t)
                print(name, proto, seed, k, {m: round(float((P[m][te].argmax(1) == y[te]).mean()), 3) for m in allm}, flush=True)
            for m in allm:
                oof[f"{proto}|{seed}|{m}"] = P[m].tolist()
            oof[f"{proto}|{seed}|folds"] = fold_ids.tolist()
            with open(os.path.join(out, f"oof_{name}.json"), "w") as fh:
                json.dump(oof, fh)
    with open(os.path.join(out, f"meta_{name}.json"), "w") as fh:
        json.dump({"y": y.tolist(), "groups": groups.tolist(), "features": feats,
                   "fit_time_s": {m: float(np.mean(v)) for m, v in times.items()}}, fh)


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
