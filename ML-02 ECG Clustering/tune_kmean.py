# tune_kmean.py
# Step 3b: Tune scaler, k, and K-Means hyperparameters
# Input : results/eeg_features.csv
# Output: results/tuning_result.csv, results/tuning_best_per_k.csv,
#         results/tuning_stability.csv, results/crosstab_tuned.csv

import os
import warnings
import pandas as pd
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

warnings.filterwarnings("ignore", category=UserWarning)

OUT_DIR = "results"
RANDOM_STATE = 42


def get_scaler(name):
    if name == "standard":
        return StandardScaler()
    if name == "minmax":
        return MinMaxScaler()
    if name == "robust":
        return RobustScaler()
    raise ValueError(f"Unknown scaler: {name}")


def purity_score(y_true, y_pred):
    df_tmp = pd.DataFrame({"y": y_true, "c": y_pred})
    matched = sum(grp["y"].value_counts().max() for _, grp in df_tmp.groupby("c"))
    return float(matched / len(df_tmp)) if len(df_tmp) > 0 else 0.0


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    drop_cols = [c for c in ["file", "label", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    y_true = df["label"].astype(str)
    has_multi_label = y_true.nunique() > 1

    max_k = min(6, len(df) - 1)
    k_values = list(range(2, max_k + 1))

    rows = []
    for scaler_name in ["standard", "minmax", "robust"]:
        X = get_scaler(scaler_name).fit_transform(df[feature_cols])
        for k in k_values:
            for init in ["k-means++", "random"]:
                for n_init in [1, 10, 20]:
                    for max_iter in [100, 300]:
                        for algo in ["lloyd", "elkan"]:
                            km = KMeans(
                                n_clusters=k,
                                init=init,
                                n_init=n_init,
                                max_iter=max_iter,
                                algorithm=algo,
                                random_state=RANDOM_STATE,
                            )
                            preds = km.fit_predict(X)
                            n_uniq = len(set(preds))
                            sil = (
                                float(silhouette_score(X, preds))
                                if 1 < n_uniq < len(X)
                                else 0.0
                            )
                            ari = float(adjusted_rand_score(y_true, preds)) if has_multi_label else 0.0
                            pur = purity_score(y_true, preds)
                            rows.append({
                                "scaler": scaler_name,
                                "k": k,
                                "init": init,
                                "n_init": n_init,
                                "max_iter": max_iter,
                                "algorithm": algo,
                                "inertia": float(km.inertia_),
                                "silhouette": sil,
                                "ARI_5class": ari,
                                "purity_seizure": pur,
                            })

    tune_df = pd.DataFrame(rows)
    tune_df.to_csv(os.path.join(OUT_DIR, "tuning_result.csv"), index=False)

    best_per_k = (
        tune_df.sort_values("silhouette", ascending=False)
        .groupby(["scaler", "k"], as_index=False)
        .first()
    )
    best_per_k.to_csv(os.path.join(OUT_DIR, "tuning_best_per_k.csv"), index=False)

    k_stab = min(3, max_k)
    X_std = StandardScaler().fit_transform(df[feature_cols])
    stab_rows = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            for seed in range(10):
                km = KMeans(n_clusters=k_stab, init=init, n_init=n_init, random_state=seed)
                preds = km.fit_predict(X_std)
                ari = float(adjusted_rand_score(y_true, preds)) if has_multi_label else 0.0
                stab_rows.append({
                    "init": init,
                    "n_init": n_init,
                    "seed": seed,
                    "inertia": float(km.inertia_),
                    "ARI_5class": ari,
                })
    stab_df = pd.DataFrame(stab_rows)
    stab_df.to_csv(os.path.join(OUT_DIR, "tuning_stability.csv"), index=False)

    best_row = tune_df.sort_values("silhouette", ascending=False).iloc[0]
    X_best = get_scaler(best_row["scaler"]).fit_transform(df[feature_cols])
    km_best = KMeans(
        n_clusters=int(best_row["k"]),
        init=best_row["init"],
        n_init=int(best_row["n_init"]),
        max_iter=int(best_row["max_iter"]),
        algorithm=best_row["algorithm"],
        random_state=RANDOM_STATE,
    )
    best_preds = km_best.fit_predict(X_best)
    pd.crosstab(y_true, best_preds).to_csv(os.path.join(OUT_DIR, "crosstab_tuned.csv"))

    print("Saved tuning outputs in", OUT_DIR)