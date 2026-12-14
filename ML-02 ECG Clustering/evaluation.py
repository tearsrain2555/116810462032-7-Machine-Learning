# evaluation.py
# Step 4: Evaluate clustering quality & compare with label
# Input : results/eeg_features.csv, results/cluster_result.csv
# Output: results/evaluation.csv, results/crosstab_k5.csv, results/crosstab_k2.csv

import os
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, adjusted_rand_score, normalized_mutual_info_score

OUT_DIR = "results"


def cluster_purity(y_true, y_pred):
    df_tmp = pd.DataFrame({"y": y_true, "c": y_pred})
    total = len(df_tmp)
    if total == 0:
        return 0.0
    matched = sum(grp["y"].value_counts().max() for _, grp in df_tmp.groupby("c"))
    return float(matched / total)


def evaluate_one(X, y_true, y_pred, name):
    n_clusters = len(set(y_pred))
    sil = float(silhouette_score(X, y_pred)) if 1 < n_clusters < len(X) else 0.0
    n_labels = len(set(y_true))
    if n_labels > 1:
        ari = float(adjusted_rand_score(y_true, y_pred))
        nmi = float(normalized_mutual_info_score(y_true, y_pred))
    else:
        ari = 0.0
        nmi = 0.0
    pur = cluster_purity(y_true, y_pred)
    return {"model": name, "silhouette": sil, "ARI": ari, "NMI": nmi, "purity": pur}


if __name__ == "__main__":
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))

    drop_cols = [c for c in ["file", "label", "mean"] if c in feat.columns]
    feature_cols = [c for c in feat.columns if c not in drop_cols]
    X = StandardScaler().fit_transform(feat[feature_cols])

    y_true = res["label"].astype(str)
    rows = [
        evaluate_one(X, y_true, res["cluster_main"], "KMeans (main)"),
        evaluate_one(X, y_true, res["cluster_k2"], "KMeans (k=2)"),
    ]
    ev_df = pd.DataFrame(rows)
    ev_df.to_csv(os.path.join(OUT_DIR, "evaluation.csv"), index=False)

    ct_main = pd.crosstab(y_true, res["cluster_main"])
    ct_main.to_csv(os.path.join(OUT_DIR, "crosstab_k5.csv"))

    ct_k2 = pd.crosstab(y_true, res["cluster_k2"])
    ct_k2.to_csv(os.path.join(OUT_DIR, "crosstab_k2.csv"))

    print(ev_df.to_string(index=False))
    print("Saved -> results/evaluation.csv, results/crosstab_k5.csv, results/crosstab_k2.csv")