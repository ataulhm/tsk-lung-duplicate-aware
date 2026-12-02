"""Summary metrics, unique-record bootstrap CIs, McNemar, calibration.
usage: python3 summarize_results.py OUTDIR
"""
import json, sys, os
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, roc_auc_score

OUT = sys.argv[1]
MODELS = ["LogReg", "DT", "RF", "SVM", "MLP", "TSK-R4", "TSK-R8", "TSK-R16", "ANFIS-grid4"]
SEEDS = (42, 43, 44)


def brier(P, y):
    Y = np.eye(P.shape[1])[y]; return float(((P - Y) ** 2).sum(1).mean())


def ece(P, y, bins=10):
    conf = P.max(1); pred = P.argmax(1); e = 0.0
    edges = np.linspace(0, 1, bins + 1)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (conf > a) & (conf <= b)
        if m.any(): e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def auc(P, y):
    return float(roc_auc_score(y, P[:, 1]) if P.shape[1] == 2 else roc_auc_score(y, P, multi_class="ovr", average="macro"))


def metrics(P, y):
    p = P.argmax(1)
    return dict(acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro"), bacc=balanced_accuracy_score(y, p),
                auc=auc(P, y), brier=brier(P, y), ece=ece(P, y))


rows, ci_rows, mc_rows, sens_rows, rel = [], [], [], [], {}
for ds in ("D1", "D2"):
    oof = json.load(open(os.path.join(OUT, f"oof_{ds}.json"))); meta = json.load(open(os.path.join(OUT, f"meta_{ds}.json")))
    y = np.array(meta["y"]); g = np.array(meta["groups"])
    first = np.unique(g, return_index=True)[1]  # one row per unique record (identical rows share fold and prediction)
    yu = y[first]
    for proto in ("naive", "grouped"):
        for m in MODELS:
            ms = [metrics(np.array(oof[f"{proto}|{s}|{m}"]), y) for s in SEEDS]
            mu = [metrics(np.array(oof[f"{proto}|{s}|{m}"])[first], yu) for s in SEEDS] if proto == "grouped" else None
            r = dict(dataset=ds, protocol=proto, model=m)
            for k in ms[0]:
                r[k + "_mean"] = np.mean([x[k] for x in ms]); r[k + "_std"] = np.std([x[k] for x in ms], ddof=1)  # sample SD over seeds
            if mu:
                r["acc_unique"] = np.mean([x["acc"] for x in mu]); r["f1_unique"] = np.mean([x["f1"] for x in mu])
            r["fit_time_s"] = meta["fit_time_s"][m]
            rows.append(r)
    # bootstrap CIs on unique records, grouped protocol, seed-averaged probabilities
    rng = np.random.default_rng(0)
    Pavg = {m: np.mean([np.array(oof[f"grouped|{s}|{m}"]) for s in SEEDS], 0)[first] for m in MODELS}
    B = 2000; idx = rng.integers(0, len(yu), (B, len(yu)))
    for m in MODELS:
        pr = Pavg[m].argmax(1)
        accs = (pr[idx] == yu[idx]).mean(1)
        f1s = np.array([f1_score(yu[i], pr[i], average="macro") for i in idx])
        ci_rows.append(dict(dataset=ds, model=m, acc=(pr == yu).mean(), acc_lo=np.percentile(accs, 2.5), acc_hi=np.percentile(accs, 97.5),
                            f1=f1_score(yu, pr, average="macro"), f1_lo=np.percentile(f1s, 2.5), f1_hi=np.percentile(f1s, 97.5),
                            brier=brier(Pavg[m], yu), ece=ece(Pavg[m], yu)))
    # sensitivity: one record per distinct (profile, label) pair instead of one per profile
    # (differs from the profile-level set only where a profile carries conflicting labels, e.g. D2: 276 vs 275)
    distinct = np.unique(np.stack([g, y], 1), axis=0, return_index=True)[1]
    for m in MODELS:
        sens_rows.append(dict(dataset=ds, model=m, n_profiles=len(first), acc_profiles=float((Pavg[m].argmax(1) == yu).mean()),
                              n_distinct_rows=len(distinct),
                              acc_distinct_rows=float((np.mean([np.array(oof[f"grouped|{s}|{m}"]) for s in SEEDS], 0)[distinct].argmax(1) == y[distinct]).mean())))
    # McNemar exact, TSK-R8 vs others, unique records (one record per predictor profile), grouped, per seed; Holm-adjusted per seed
    for m in MODELS:
        if m == "TSK-R8": continue
        ps = []
        for s in SEEDS:
            a = np.array(oof[f"grouped|{s}|TSK-R8"]).argmax(1)[first] == yu
            b = np.array(oof[f"grouped|{s}|{m}"]).argmax(1)[first] == yu
            n01, n10 = int((a & ~b).sum()), int((~a & b).sum())
            ps.append((n01, n10, 1.0 if n01 + n10 == 0 else binomtest(n01, n01 + n10, 0.5).pvalue))
        mc_rows.append(dict(dataset=ds, vs=m, tsk_only=sum(p[0] for p in ps), other_only=sum(p[1] for p in ps),
                            p_min=min(p[2] for p in ps), p_max=max(p[2] for p in ps), _p=[p[2] for p in ps]))
    # Holm adjustment over the eight comparisons, separately for each seed of this dataset
    cur = [r for r in mc_rows if r["dataset"] == ds]
    for k in range(len(SEEDS)):
        p = np.array([r["_p"][k] for r in cur]); o = np.argsort(p); adj = np.empty_like(p); run = 0.0
        for rank, i in enumerate(o):
            run = max(run, (len(p) - rank) * p[i]); adj[i] = min(1.0, run)
        for r, q in zip(cur, adj): r.setdefault("_h", []).append(float(q))
    for r in cur:
        r["p_holm_min"], r["p_holm_max"] = min(r["_h"]), max(r["_h"]); del r["_p"], r["_h"]
    # reliability curves (grouped, seed-averaged, all rows, top-class confidence)
    for m in ("TSK-R8", "RF", "LogReg", "ANFIS-grid4"):
        P = np.mean([np.array(oof[f"grouped|{s}|{m}"]) for s in SEEDS], 0); conf = P.max(1); corr = P.argmax(1) == y
        edges = np.linspace(0, 1, 11); pts = []
        for a, b in zip(edges[:-1], edges[1:]):
            k = (conf > a) & (conf <= b)
            if k.sum() >= 5: pts.append([float(conf[k].mean()), float(corr[k].mean()), int(k.sum())])
        rel[f"{ds}|{m}"] = pts

pd.DataFrame(rows).round(4).to_csv(os.path.join(OUT, "summary_metrics.csv"), index=False)
pd.DataFrame(ci_rows).round(4).to_csv(os.path.join(OUT, "bootstrap_ci.csv"), index=False)
pd.DataFrame(mc_rows).to_csv(os.path.join(OUT, "mcnemar_tests.csv"), index=False)
pd.DataFrame(sens_rows).round(4).to_csv(os.path.join(OUT, "unique_record_sensitivity.csv"), index=False)
json.dump(rel, open(os.path.join(OUT, "reliability.json"), "w"))
print(pd.DataFrame(rows)[["dataset", "protocol", "model", "acc_mean", "acc_std", "f1_mean", "auc_mean", "brier_mean", "ece_mean"]].round(3).to_string())
print(pd.DataFrame(ci_rows).round(3).to_string()); print(pd.DataFrame(mc_rows).to_string())
