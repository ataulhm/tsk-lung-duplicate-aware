"""Naive vs duplicate-aware CV on two clinical lung-cancer datasets.

D1 = 'cancer patient data sets.csv' (1000 rows, 23 features, 3 classes)
D2 = 'survey lung cancer.csv' (309 rows, 15 features, 2 classes)
Protocols: naive (StratifiedKFold) vs grouped (StratifiedGroupKFold, group = identical feature vector)
Seeds 42/43/44 x 5 folds. Saves out-of-fold probabilities for calibration and bootstrap analysis.
usage: python3 run_cv_experiments.py D1|D2 OUTDIR
"""
import json, sys, os, time, itertools
import numpy as np, pandas as pd
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
import tensorflow as tf
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.feature_selection import mutual_info_classif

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


class TSK(tf.keras.layers.Layer):
    """First-order TSK: Gaussian MFs, normalised firing (softmax of -distance), linear consequents."""
    def __init__(self, R, D, C, **kw):
        super().__init__(**kw); self.R, self.D, self.C = R, D, C
    def build(self, s):
        self.c = self.add_weight(shape=(self.R, self.D), initializer="random_normal", name="centers")
        self.s = self.add_weight(shape=(self.R, self.D), initializer=tf.keras.initializers.Constant(1.0), name="sigmas")
        self.W = self.add_weight(shape=(self.R, self.D, self.C), initializer="random_normal", name="W")
        self.b = self.add_weight(shape=(self.R, self.C), initializer="zeros", name="b")
    def firing(self, x):
        sig = tf.nn.softplus(self.s) + 1e-6
        dist = tf.reduce_sum(tf.square(tf.expand_dims(x, 1) - self.c) / (2 * tf.square(sig)), -1)
        return tf.nn.softmax(-dist, -1)
    def call(self, x):
        w = self.firing(x)
        lin = tf.einsum("bd,rdc->brc", x, self.W) + self.b
        return tf.reduce_sum(tf.expand_dims(w, -1) * lin, 1)


class ANFISGrid(tf.keras.layers.Layer):
    """Classic ANFIS-style grid partition: 2 shared Gaussian MFs per input, all 2^D rules (D small)."""
    def __init__(self, D, C, **kw):
        super().__init__(**kw); self.D, self.C = D, C
        self.idx = np.array(list(itertools.product([0, 1], repeat=D)), dtype=np.int32)  # (R, D)
        self.R = len(self.idx)
    def build(self, s):
        self.m = self.add_weight(shape=(self.D, 2), initializer=tf.keras.initializers.Constant([[-1.0, 1.0]] * self.D), name="mf_c")
        self.s = self.add_weight(shape=(self.D, 2), initializer=tf.keras.initializers.Constant(1.0), name="mf_s")
        self.W = self.add_weight(shape=(self.R, self.D, self.C), initializer="random_normal", name="W")
        self.b = self.add_weight(shape=(self.R, self.C), initializer="zeros", name="b")
    def call(self, x):
        sig = tf.nn.softplus(self.s) + 1e-6
        cr = tf.stack([tf.gather(self.m[d], self.idx[:, d]) for d in range(self.D)], 1)   # (R, D)
        sr = tf.stack([tf.gather(sig[d], self.idx[:, d]) for d in range(self.D)], 1)
        dist = tf.reduce_sum(tf.square(tf.expand_dims(x, 1) - cr) / (2 * tf.square(sr)), -1)
        w = tf.nn.softmax(-dist, -1)
        lin = tf.einsum("bd,rdc->brc", x, self.W) + self.b
        return tf.reduce_sum(tf.expand_dims(w, -1) * lin, 1)


def fit_keras(layer, Xtr, ytr, seed, epochs=150, groups=None):
    """Adam, early stopping on 15% of the training data.
    groups=None : last 15% of rows (used only on unique records, where rows cannot repeat).
    groups given: a GroupShuffleSplit, so records of one group are all in the fit part or all in the
                  validation part (pass np.arange(n) for a plain random split)."""
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((Xtr.shape[1],))
    m = tf.keras.Model(inp, layer(inp))
    m.compile(tf.keras.optimizers.Adam(1e-2), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    cb = [tf.keras.callbacks.EarlyStopping("val_loss", patience=15, restore_best_weights=True)]
    if groups is None:
        m.fit(Xtr, ytr, validation_split=0.15, epochs=epochs, batch_size=32, verbose=0, callbacks=cb)
    else:
        fit_i, val_i = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, groups))
        m.fit(Xtr[fit_i], ytr[fit_i], validation_data=(Xtr[val_i], ytr[val_i]), epochs=epochs, batch_size=32,
              verbose=0, callbacks=cb)
    return m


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
            for k, (tr, te) in enumerate(cv.split(X, y, groups)):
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
            json.dump(oof, open(os.path.join(out, f"oof_{name}.json"), "w"))
    json.dump({"y": y.tolist(), "groups": groups.tolist(), "features": feats,
               "fit_time_s": {m: float(np.mean(v)) for m, v in times.items()}},
              open(os.path.join(out, f"meta_{name}.json"), "w"))


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2])
