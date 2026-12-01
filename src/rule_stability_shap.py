"""Rule stability across seeds and SHAP (RF) vs TSK permutation importance, on unique records.
usage: python3 rule_stability_shap.py D1|D2 OUTDIR [N_RULES]   (default 4 rules; output rules_D*.json, or rules_D*_R8.json for 8 rules)
"""
import json, sys, os
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_cv_experiments import load, TSK, fit_keras, softmax
from scipy.optimize import linear_sum_assignment
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import adjusted_rand_score
import shap

ds, OUT = sys.argv[1], sys.argv[2]
X, y, g, feats = load(ds)
first = np.unique(g, return_index=True)[1]
Xu, yu = X[first], y[first]
C = len(np.unique(y)); R = int(sys.argv[3]) if len(sys.argv) > 3 else 4
sc = StandardScaler().fit(Xu); Z = sc.transform(Xu)

runs = []
for seed in range(42, 52):
    km = fit_keras(TSK(R, Z.shape[1], C), Z, yu, seed, epochs=300)
    layer = km.layers[-1]
    cen = layer.c.numpy(); w = layer.firing(Z.astype(np.float32)).numpy()
    dom = w.argmax(1)  # dominant rule per record
    # class each rule votes for at its own centre
    lin = np.einsum("rd,rdc->rc", cen, layer.W.numpy()) + layer.b.numpy()
    acc = float((softmax(km.predict(Z, verbose=0)).argmax(1) == yu).mean())
    active = [r for r in range(R) if (dom == r).any()]
    runs.append(dict(seed=seed, cen=cen, dom=dom, rule_class=lin.argmax(1), active=active, acc=acc, model=km))

ref = runs[0]
stab = []
for r in runs[1:]:
    ari = adjusted_rand_score(ref["dom"], r["dom"])
    cost = ((ref["cen"][:, None, :] - r["cen"][None]) ** 2).sum(-1)
    a, b = linear_sum_assignment(cost)
    same_class = float(np.mean([ref["rule_class"][i] == r["rule_class"][j] for i, j in zip(a, b) if i in ref["active"]]))
    stab.append(dict(seed=r["seed"], ari=float(ari), matched_rule_class_agree=same_class, n_active=len(r["active"]), acc=r["acc"]))
# pairwise ARI over all seed pairs
pair = [adjusted_rand_score(runs[i]["dom"], runs[j]["dom"]) for i in range(len(runs)) for j in range(i + 1, len(runs))]

# permutation importance of the seed-42 TSK (accuracy drop, 20 repeats) and RF SHAP
rng = np.random.default_rng(0); km = ref["model"]
base = ref["acc"]; perm = []
for d in range(Z.shape[1]):
    drops = []
    for _ in range(20):
        Zp = Z.copy(); Zp[:, d] = rng.permutation(Zp[:, d])
        drops.append(base - (softmax(km.predict(Zp, verbose=0)).argmax(1) == yu).mean())
    perm.append(float(np.mean(drops)))
rf = RandomForestClassifier(300, random_state=42, n_jobs=2).fit(Z, yu)
sv = shap.TreeExplainer(rf).shap_values(Z)
sv = np.array(sv)
imp_shap = np.abs(sv).mean(axis=tuple(i for i in range(sv.ndim) if sv.shape[i] != Z.shape[1]))
rho, p = spearmanr(perm, imp_shap)
top5_t = set(np.argsort(-np.array(perm))[:5]); top5_s = set(np.argsort(-imp_shap)[:5])

res = dict(dataset=ds, n_unique=int(len(yu)), stability=stab,
           ari_pairwise_mean=float(np.mean(pair)), ari_pairwise_min=float(np.min(pair)),
           n_active_rules=[len(r["active"]) for r in runs], acc_per_seed=[r["acc"] for r in runs],
           tsk_perm_importance=dict(zip(feats, perm)), rf_mean_abs_shap=dict(zip(feats, imp_shap.tolist())),
           spearman_rho=float(rho), spearman_p=float(p), top5_overlap=len(top5_t & top5_s),
           top5_tsk=[feats[i] for i in sorted(top5_t, key=lambda i: -perm[i])],
           top5_shap=[feats[i] for i in sorted(top5_s, key=lambda i: -imp_shap[i])])
# readable rules for seed 42 (centres back on original scale)
rules = []
for r in range(R):
    c = sc.inverse_transform(ref["cen"][r:r + 1])[0]
    rules.append(dict(rule=r + 1, records=int((ref["dom"] == r).sum()), votes_class=int(ref["rule_class"][r]),
                      centre={f: round(float(v), 2) for f, v in zip(feats, c)}))
res["rules_seed42"] = rules
res["n_rules"] = R
suffix = "" if R == 4 else f"_R{R}"
json.dump(res, open(os.path.join(OUT, f"rules_{ds}{suffix}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("rules_seed42", "tsk_perm_importance", "rf_mean_abs_shap")}, indent=1))
