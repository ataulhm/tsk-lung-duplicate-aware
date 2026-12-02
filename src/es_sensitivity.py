"""Early-stopping sensitivity for the neural models under grouped CV.

Mode "group_es": early stopping on a GroupShuffleSplit (15% of training profiles) -- the main protocol.
Mode "fixed150": no early stopping, a fixed budget of 150 epochs on all training rows.
Also records, for each fold, the epoch with the lowest validation loss and the share of validation rows
that a row-order split (last 15% of rows, the earlier code) would have shared with the fit part.
Usage: python es_sensitivity.py D1|D2 OUT_DIR [SEEDS, e.g. 42,43,44]
"""
import os, sys, json, numpy as np, pandas as pd, tensorflow as tf
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import mutual_info_classif
from run_cv_experiments import load, TSK, ANFISGrid, softmax


def fit(layer, Xtr, ytr, gtr, seed, mode):
    tf.keras.utils.set_random_seed(seed)
    inp = tf.keras.Input((Xtr.shape[1],)); m = tf.keras.Model(inp, layer(inp))
    m.compile(tf.keras.optimizers.Adam(1e-2), tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True))
    if mode == "fixed150":
        m.fit(Xtr, ytr, epochs=150, batch_size=32, verbose=0); return m, 150
    fi, vi = next(GroupShuffleSplit(n_splits=1, test_size=0.15, random_state=seed).split(Xtr, ytr, gtr))
    cb = [tf.keras.callbacks.EarlyStopping("val_loss", patience=15, restore_best_weights=True)]
    h = m.fit(Xtr[fi], ytr[fi], validation_data=(Xtr[vi], ytr[vi]), epochs=150, batch_size=32, verbose=0, callbacks=cb)
    return m, int(np.argmin(h.history["val_loss"])) + 1


def main(name, out, seeds=(42, 43, 44)):
    os.makedirs(out, exist_ok=True)
    X, y, g, _ = load(name); C = len(np.unique(y)); N = len(y)
    rows, folds = [], []
    tag = "" if seeds == (42, 43, 44) else "_s" + "-".join(map(str, seeds))
    for seed in seeds:
        cv = StratifiedGroupKFold(5, shuffle=True, random_state=seed)
        P = {}
        for k, (tr, te) in enumerate(cv.split(X, y, g)):
            sc = StandardScaler().fit(X[tr]); Xtr, Xte = sc.transform(X[tr]), sc.transform(X[te])
            cut = int(len(tr) * 0.85)
            leak = float(np.isin(g[tr][cut:], g[tr][:cut]).mean())
            mi = mutual_info_classif(Xtr, y[tr], random_state=seed); top = np.argsort(-mi)[:4]
            for mode in ("group_es", "fixed150"):
                for mname, layer, cols in [("TSK-R4", TSK(4, X.shape[1], C), None), ("TSK-R8", TSK(8, X.shape[1], C), None),
                                           ("TSK-R16", TSK(16, X.shape[1], C), None), ("ANFIS-grid4", ANFISGrid(4, C), top)]:
                    A, B = (Xtr, Xte) if cols is None else (Xtr[:, cols], Xte[:, cols])
                    km, ep = fit(layer, A, y[tr], g[tr], seed, mode)
                    P.setdefault((mode, mname), np.zeros((N, C)))[te] = softmax(km.predict(B, verbose=0))
                    folds.append(dict(dataset=name, seed=seed, fold=k, mode=mode, model=mname, best_epoch=ep,
                                      rowsplit_val_shared=round(leak, 3)))
        for (mode, mname), p in P.items():
            rows.append(dict(dataset=name, seed=seed, mode=mode, model=mname, acc=float((p.argmax(1) == y).mean())))
        # write after every seed, so an interrupted run keeps the finished seeds
        pd.DataFrame(rows).to_csv(os.path.join(out, f"es_sensitivity_{name}{tag}.csv"), index=False)
        pd.DataFrame(folds).to_csv(os.path.join(out, f"es_folds_{name}{tag}.csv"), index=False)
        print(name, seed, "done", flush=True)


if __name__ == "__main__":
    seeds = tuple(int(s) for s in sys.argv[3].split(",")) if len(sys.argv) > 3 else (42, 43, 44)
    main(sys.argv[1], sys.argv[2], seeds)
