# k_mean.py
# Step 3: K-Means clustering
# Input : results/eeg_features.csv
# Output: results/elbow_result.csv
#         results/cluster_result.csv
#         results/cluster_centers.csv

import os
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

OUT_DIR = "results"
K_MAIN = 5
RANDOM_STATE = 42


def load_features():
    df = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    drop_cols = [c for c in ["file", "label", "mean"] if c in df.columns]
    feature_cols = [c for c in df.columns if c not in drop_cols]
    return df, feature_cols


def run_elbow(X, k_min=2, k_max=8):
    max_valid_k = min(k_max, len(X) - 1)
    rows = []
    for k in range(k_min, max_valid_k + 1):
        model = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(X)
        sil = silhouette_score(X, labels) if len(set(labels)) > 1 else 0.0
        rows.append([k, model.inertia_, sil])
        print(f"k = {k} | inertia = {model.inertia_:.2f} | silhouette = {sil:.4f}")
    return pd.DataFrame(rows, columns=["k", "inertia", "silhouette"])


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)
    df, feature_cols = load_features()
    print(f"Use {len(feature_cols)} features on {len(df)} samples")

    scaler = StandardScaler()
    X = scaler.fit_transform(df[feature_cols])

    print("\n--- Elbow method ---")
    elbow = run_elbow(X, k_min=2, k_max=8)
    elbow.to_csv(os.path.join(OUT_DIR, "elbow_result.csv"), index=False)

    k_main = min(K_MAIN, max(2, len(df) - 1))
    km_main = KMeans(n_clusters=k_main, n_init=10, random_state=RANDOM_STATE)
    cluster_main = km_main.fit_predict(X)

    km2 = KMeans(n_clusters=2, n_init=10, random_state=RANDOM_STATE)
    cluster_k2 = km2.fit_predict(X)

    n_comp = min(2, X.shape[1], len(df))
    pca = PCA(n_components=n_comp, random_state=RANDOM_STATE)
    X_pca = pca.fit_transform(X)
    print("PCA explained variance:", pca.explained_variance_ratio_.round(3))

    result = df[["file", "label"]].copy()
    result["cluster_main"] = cluster_main
    result["cluster_k5"] = cluster_main  # คงชื่อคอลัมน์ไว้ให้เข้ากับโค้ดเดิม
    result["cluster_k2"] = cluster_k2
    result["pc1"] = X_pca[:, 0]
    result["pc2"] = X_pca[:, 1] if n_comp > 1 else 0.0
    result.to_csv(os.path.join(OUT_DIR, "cluster_result.csv"), index=False)

    centers = scaler.inverse_transform(km_main.cluster_centers_)
    centers_df = pd.DataFrame(centers, columns=feature_cols)
    centers_df.insert(0, "cluster", range(k_main))
    centers_df.to_csv(os.path.join(OUT_DIR, "cluster_centers.csv"), index=False)

    print("\nCluster size (main):")
    print(result["cluster_main"].value_counts().sort_index())
    print("Saved -> results/elbow_result.csv, results/cluster_result.csv, results/cluster_centers.csv")