"""Consensus rule base for the TSK classifier.

Procedure (on a training set):
  1. Train S=10 four-rule TSK models (different seeds) on the unique training records.
  2. Pool the antecedents (centre, width) of every rule that is dominant for >=1 training record.
  3. Cluster pooled centres with k-means (K = 4); keep clusters that contain rules from >= half of the seeds.
  4. Consensus antecedent = mean centre and mean width of the cluster.
  5. Fix antecedents; fit the linear consequents by multinomial logistic regression on firing-weighted [x, 1]
     (exactly a first-order TSK with fixed antecedents).
Evaluation:
  A. Accuracy: grouped 5-fold CV (split seeds 42/43/44), consensus vs a single TSK-R4 (seed 42).
  B. Stability: on all unique records, build the consensus from three disjoint seed batches
     (42-51, 52-61, 62-71) and compare record-to-rule partitions (ARI), versus single models.
usage: python3 consensus_rules.py D1|D2 OUTDIR
"""
import os, sys, json, itertools
import numpy as np
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_cv_experiments import load, TSK, fit_keras, softmax
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, adjusted_rand_score

ds, OUT = sys.argv[1], sys.argv[2]; os.makedirs(OUT, exist_ok=True)
X, y, g, feats = load(ds)
C = len(np.unique(y)); R = 4


def firing(Z, cen, sig):
    d = (((Z[:, None, :] - cen[None]) ** 2) / (2 * sig[None] ** 2)).sum(-1)
    d = d - d.min(1, keepdims=True); e = np.exp(-d); return e / e.sum(1, keepdims=True)


def single(Z, yy, seed):
    km = fit_keras(TSK(R, Z.shape[1], C), Z, yy, seed, epochs=300)
    L = km.layers[-1]
    sig = np.log1p(np.exp(L.s.numpy())) + 1e-6
    return km, L.c.numpy(), sig


class Consensus:
    def __init__(self, cen, sig, clf):
        self.cen, self.sig, self.clf = cen, sig, clf
    def feat(self, Z):
        w = firing(Z, self.cen, self.sig); Za = np.hstack([Z, np.ones((len(Z), 1))])
        return (w[:, :, None] * Za[:, None, :]).reshape(len(Z), -1)
    def proba(self, Z):
        return self.clf.predict_proba(self.feat(Z))
    def dominant(self, Z):
        return firing(Z, self.cen, self.sig).argmax(1)


def build_consensus(Z, yy, seeds):
    pool_c, pool_s, pool_seed = [], [], []
    for s in seeds:
        _, cen, sig = single(Z, yy, s)
        dom = firing(Z, cen, sig).argmax(1)
        for r in np.unique(dom):
            pool_c.append(cen[r]); pool_s.append(sig[r]); pool_seed.append(s)
    pool_c, pool_s, pool_seed = map(np.array, (pool_c, pool_s, pool_seed))
    k = min(R, len(pool_c))
    lab = KMeans(k, n_init=20, random_state=0).fit_predict(pool_c)
    keep = [c for c in range(k) if len(set(pool_seed[lab == c])) >= len(seeds) / 2]
    cen = np.array([pool_c[lab == c].mean(0) for c in keep]); sig = np.array([pool_s[lab == c].mean(0) for c in keep])
    support = [len(set(pool_seed[lab == c])) for c in keep]
    m = Consensus(cen, sig, None)
    m.clf = LogisticRegression(max_iter=5000, C=1.0).fit(m.feat(Z), yy)
    return m, support, len(pool_c)


res = {"dataset": ds}
RULES_ONLY = len(sys.argv) > 3
# ---- A. grouped CV accuracy (train on unique training records, test on all test rows)
rows = []
for split_seed in (() if RULES_ONLY else (42, 43, 44)):
    cv = StratifiedGroupKFold(5, shuffle=True, random_state=split_seed)
    Pc = np.zeros((len(y), C)); Ps = np.zeros((len(y), C)); nrules = []
    for tr, te in cv.split(X, y, g):
        u = tr[np.unique(g[tr], return_index=True)[1]]
        sc = StandardScaler().fit(X[u]); Zu, Zte = sc.transform(X[u]).astype(np.float32), sc.transform(X[te]).astype(np.float32)
        m, sup, _ = build_consensus(Zu, y[u], range(42, 52)); nrules.append(len(m.cen))
        Pc[te] = m.proba(Zte)
        km, _, _ = single(Zu, y[u], 42); Ps[te] = softmax(km.predict(Zte, verbose=0))
    for name, P in (("consensus", Pc), ("single_R4", Ps)):
        p = P.argmax(1)
        rows.append(dict(split_seed=split_seed, model=name, acc=accuracy_score(y, p), f1=f1_score(y, p, average="macro"),
                         n_rules=nrules if name == "consensus" else [R] * 5))
    print(rows[-2], rows[-1], flush=True)
res["cv"] = rows

# ---- B. stability on all unique records
first = np.unique(g, return_index=True)[1]
sc = StandardScaler().fit(X[first]); Zu = sc.transform(X[first]).astype(np.float32); yu = y[first]
batches = [range(42, 52)] if RULES_ONLY else [range(42, 52), range(52, 62), range(62, 72)]
cons = [build_consensus(Zu, yu, b) for b in batches]
doms = [m.dominant(Zu) for m, _, _ in cons]
if not RULES_ONLY: res["consensus_ari_pairs"] = [float(adjusted_rand_score(doms[i], doms[j])) for i, j in itertools.combinations(range(3), 2)]
res["consensus_n_rules"] = [len(m.cen) for m, _, _ in cons]
res["consensus_support"] = [s for _, s, _ in cons]
res["consensus_train_acc"] = [float(accuracy_score(yu, m.proba(Zu).argmax(1))) for m, _, _ in cons]
# rule-level agreement: match consensus centres of batch 0 with batches 1, 2; distance in z-units per feature
match = []
for j in (() if RULES_ONLY else (1, 2)):
    a, b = cons[0][0].cen, cons[j][0].cen
    from scipy.optimize import linear_sum_assignment
    cost = ((a[:, None] - b[None]) ** 2).sum(-1); ii, jj = linear_sum_assignment(cost)
    match.append(float(np.sqrt(cost[ii, jj] / Zu.shape[1]).mean()))
res["consensus_centre_rms_shift_z"] = match
# readable consensus rules (batch 0) on original scale, with the class each rule's consequent favours at its centre
m0 = cons[0][0]
rules = []
for r in range(len(m0.cen)):
    c = sc.inverse_transform(m0.cen[r:r + 1])[0]
    cls = int(m0.proba(m0.cen[r:r + 1].astype(np.float32)).argmax(1)[0])
    rules.append(dict(rule=r + 1, records=int((doms[0] == r).sum()), predicts=cls, record_classes=np.bincount(yu[doms[0] == r], minlength=C).tolist(), support_seeds=int(cons[0][1][r]),
                      centre={f: round(float(v), 2) for f, v in zip(feats, c)}))
res["consensus_rules_batch0"] = rules
json.dump(res, open(os.path.join(OUT, f"consensus_{ds}{'_rules' if RULES_ONLY else ''}.json"), "w"), indent=1)
print(json.dumps({k: v for k, v in res.items() if k not in ("consensus_rules_batch0", "cv")}, indent=1))
