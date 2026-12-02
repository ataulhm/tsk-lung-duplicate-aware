"""Duplicate audit (Table 1 and Section 3.2 of the paper).

Groups are predictor profiles: records with identical feature values, labels not compared.
Also reports whole-row duplicates (features + label), which is what a plain drop-duplicates step removes,
and shows that D1's identifier columns hide all duplicates.
usage: python3 duplicate_audit.py OUTDIR      (data read from DATA_DIR, default ../data)
"""
import os, sys, json
import pandas as pd

DATA = os.environ.get("DATA_DIR", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data"))
OUT = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(OUT, exist_ok=True)

FILES = {"D1": ("cancer patient data sets.csv", ["index", "Patient Id"]),
         "D2": ("survey lung cancer.csv", [])}
res = {}
for ds, (fname, id_cols) in FILES.items():
    d = pd.read_csv(os.path.join(DATA, fname))
    label = d.columns[-1]
    feats = [c for c in d.columns if c not in id_cols + [label]]
    prof = d.groupby(feats, dropna=False)[label]
    n_labels = prof.nunique()
    conflict = n_labels[n_labels > 1]
    rows_conflict = d.merge(conflict.reset_index()[feats], on=feats)
    res[ds] = dict(
        records=len(d), features=len(feats), label_column=label,
        class_counts={str(k): int(v) for k, v in d[label].value_counts().sort_index().items()},
        duplicates_all_columns_incl_ids=int(d.duplicated().sum()),
        predictor_profiles=int(prof.ngroups),
        records_duplicating_another_features_only=int(d.duplicated(subset=feats).sum()),
        duplicate_rows_features_and_label=int(d.duplicated(subset=feats + [label]).sum()),
        rows_left_after_whole_row_dedup=int(len(d) - d.duplicated(subset=feats + [label]).sum()),
        profiles_with_conflicting_labels=int(len(conflict)),
        records_in_conflicting_profiles=int(len(rows_conflict)),
        conflicting_profiles=rows_conflict[feats[:3] + [label]].to_dict("records"),
        profile_size_counts={int(k): int(v) for k, v in prof.size().value_counts().sort_index().items()},
    )
json.dump(res, open(os.path.join(OUT, "duplicate_audit.json"), "w"), indent=1, default=str)
print(json.dumps(res, indent=1, default=str))
