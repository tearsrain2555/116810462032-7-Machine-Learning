# plot_result.py
# Step 5: Read .csv results and save figures
# Input : results/*.csv
# Output: figures/*.png

import os
import pandas as pd
import matplotlib.pyplot as plt

OUT_DIR = "results"
FIG_DIR = "figures"
FS = 125.0
CMAP = plt.get_cmap("tab10")


def plot_raw_signal():
    raw = pd.read_csv(os.path.join(OUT_DIR, "eeg_raw.csv"))
    signal_cols = [c for c in raw.columns if c.startswith("x")]
    if not signal_cols or raw.empty:
        return
    time = [i / FS for i in range(len(signal_cols))]
    n_show = min(5, len(raw))

    fig, axes = plt.subplots(n_show, 1, figsize=(12, 2.2 * n_show), sharex=True)
    if n_show == 1:
        axes = [axes]
    for i in range(n_show):
        row = raw.iloc[i]
        axes[i].plot(time, row[signal_cols].to_numpy(dtype=float), color=CMAP(i % 10), linewidth=0.6)
        axes[i].set_title(f"{row['file']} (label={row['label']})", fontsize=9)
        axes[i].set_ylabel("Value")
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "1_raw_signal.png"), dpi=150)
    plt.close()


def plot_feature_boxplot():
    feat = pd.read_csv(os.path.join(OUT_DIR, "eeg_features.csv"))
    candidates = ["std", "range", "skewness", "kurtosis", "line_length", "zero_cross"]
    show = [c for c in candidates if c in feat.columns]
    if not show:
        return

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()
    for i, col in enumerate(show):
        axes[i].boxplot(feat[col].dropna().to_numpy(dtype=float))
        axes[i].set_title(col)
    for j in range(len(show), len(axes)):
        axes[j].axis("off")
    plt.suptitle("Feature distribution across EEG samples")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "2_feature_boxplot.png"), dpi=150)
    plt.close()


def plot_elbow():
    elbow = pd.read_csv(os.path.join(OUT_DIR, "elbow_result.csv"))
    if elbow.empty:
        return

    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.plot(elbow["k"], elbow["inertia"], "o-", color="tab:blue", label="Inertia (WCSS)")
    ax1.set_xlabel("Number of clusters (k)")
    ax1.set_ylabel("Inertia (WCSS)", color="tab:blue")

    ax2 = ax1.twinx()
    ax2.plot(elbow["k"], elbow["silhouette"], "s--", color="tab:red", label="Silhouette")
    ax2.set_ylabel("Silhouette score", color="tab:red")

    plt.title("Elbow method and Silhouette score")
    fig.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "3_elbow.png"), dpi=150)
    plt.close()


def plot_cluster_pca():
    res = pd.read_csv(os.path.join(OUT_DIR, "cluster_result.csv"))
    if res.empty:
        return

    fig, axes = plt.subplots(1, 2, figsize=(15, 6))

    labels = sorted(res["label"].astype(str).unique())
    for idx, lab in enumerate(labels):
        sub = res[res["label"].astype(str) == lab]
        axes[0].scatter(sub["pc1"], sub["pc2"], s=25, color=CMAP(idx % 10), label=f"Label: {lab}")
    axes[0].set_title("True label in PCA space")
    axes[0].set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[0].legend(fontsize=8)

    c_col = "cluster_main" if "cluster_main" in res.columns else "cluster_k5"
    clusters = sorted(res[c_col].unique())
    for idx, c in enumerate(clusters):
        sub = res[res[c_col] == c]
        axes[1].scatter(sub["pc1"], sub["pc2"], s=25, color=CMAP(idx % 10), label=f"Cluster {c}")
    axes[1].set_title(f"K-Means result (k={len(clusters)})")
    axes[1].set_xlabel("PC1")
    axes[1].set_ylabel("PC2")
    axes[1].legend(fontsize=8)

    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "4_cluster_pca_k5.png"), dpi=150)
    plt.close()

    fig, ax = plt.subplots(figsize=(8, 6))
    for idx, c in enumerate(sorted(res["cluster_k2"].unique())):
        sub = res[res["cluster_k2"] == c]
        ax.scatter(sub["pc1"], sub["pc2"], s=25, color=CMAP(idx % 10), label=f"Cluster {c}")
    ax.set_title("K-Means result (k=2)")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "5_cluster_pca_k2.png"), dpi=150)
    plt.close()


def plot_crosstab(file_name, title, out_name):
    path = os.path.join(OUT_DIR, file_name)
    if not os.path.exists(path):
        return
    ct = pd.read_csv(path, index_col=0)
    if ct.empty:
        return

    fig, ax = plt.subplots(figsize=(7, 5))
    im = ax.imshow(ct.values, cmap="Blues", aspect="auto")
    ax.set_xticks(range(len(ct.columns)))
    ax.set_xticklabels(["Cluster " + str(c) for c in ct.columns])
    ax.set_yticks(range(len(ct.index)))
    ax.set_yticklabels([str(i) for i in ct.index])
    for i in range(ct.shape[0]):
        for j in range(ct.shape[1]):
            v = ct.values[i, j]
            color = "white" if v > ct.values.max() / 2 else "black"
            ax.text(j, i, str(v), ha="center", va="center", color=color)
    ax.set_xlabel("K-Means cluster")
    ax.set_ylabel("True label")
    ax.set_title(title)
    plt.colorbar(im)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, out_name), dpi=150)
    plt.close()


def plot_evaluation():
    path = os.path.join(OUT_DIR, "evaluation.csv")
    if not os.path.exists(path):
        return
    ev = pd.read_csv(path)
    metrics = ["silhouette", "ARI", "NMI", "purity"]

    fig, ax = plt.subplots(figsize=(8, 5))
    width = 0.35
    x = range(len(metrics))
    for i in range(len(ev)):
        values = ev.loc[i, metrics].to_numpy(dtype=float)
        pos = [p + i * width for p in x]
        bars = ax.bar(pos, values, width, label=ev.loc[i, "model"])
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=8)
    ax.set_xticks([p + width / 2 for p in x])
    ax.set_xticklabels(metrics)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Clustering evaluation")
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "8_evaluation.png"), dpi=150)
    plt.close()


def plot_tuning_scaler_k():
    path = os.path.join(OUT_DIR, "tuning_best_per_k.csv")
    if not os.path.exists(path):
        return
    best = pd.read_csv(path)
    metrics = ["silhouette", "ARI_5class", "purity_seizure"]
    titles = ["Silhouette (no label)", "ARI vs labels", "Purity"]

    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for i, m in enumerate(metrics):
        for j, scaler in enumerate(["standard", "minmax", "robust"]):
            sub = best[best["scaler"] == scaler].sort_values("k")
            axes[i].plot(sub["k"], sub[m], "o-", color=CMAP(j), label=scaler)
        axes[i].set_title(titles[i])
        axes[i].set_xlabel("k")
        axes[i].set_xticks(sorted(best["k"].unique()))
        axes[i].legend()
    plt.suptitle("Tuning: effect of scaler and k")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "9_tuning_scaler_k.png"), dpi=150)
    plt.close()


def plot_tuning_params():
    path = os.path.join(OUT_DIR, "tuning_result.csv")
    if not os.path.exists(path):
        return
    t = pd.read_csv(path)
    k_target = int(t["k"].median()) if not t.empty else 2
    t = t[(t["scaler"] == "standard") & (t["k"] == k_target)]
    if t.empty:
        return
    params = ["init", "n_init", "max_iter", "algorithm"]

    fig, axes = plt.subplots(2, 4, figsize=(16, 7))
    for i, p in enumerate(params):
        mean_score = t.groupby(p)[["inertia", "silhouette"]].mean()
        names = [str(v) for v in mean_score.index]

        axes[0, i].bar(names, mean_score["inertia"], color="tab:blue")
        axes[0, i].set_title(f"{p} -> inertia (k={k_target})")

        axes[1, i].bar(names, mean_score["silhouette"], color="tab:red")
        axes[1, i].set_title(f"{p} -> silhouette (k={k_target})")
    plt.suptitle("Tuning: average effect of each parameter (standard scaler)")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "10_tuning_params.png"), dpi=150)
    plt.close()


def plot_tuning_stability():
    path = os.path.join(OUT_DIR, "tuning_stability.csv")
    if not os.path.exists(path):
        return
    st = pd.read_csv(path)
    if st.empty:
        return
    groups = []
    names = []
    for init in ["k-means++", "random"]:
        for n_init in [1, 10, 20]:
            sub = st[(st["init"] == init) & (st["n_init"] == n_init)]
            groups.append(sub)
            names.append(f"{init}\nn_init={n_init}")

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    axes[0].boxplot([g["inertia"] for g in groups], tick_labels=names)
    axes[0].set_title("Inertia over 10 random seeds")
    axes[1].boxplot([g["ARI_5class"] for g in groups], tick_labels=names)
    axes[1].set_title("ARI over 10 random seeds")
    plt.suptitle("Tuning: stability of init and n_init")
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "11_tuning_stability.png"), dpi=150)
    plt.close()


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    plot_raw_signal()
    plot_feature_boxplot()
    plot_elbow()
    plot_cluster_pca()
    plot_crosstab("crosstab_k5.csv", "True label vs Cluster (main)", "6_crosstab_k5.png")
    plot_crosstab("crosstab_k2.csv", "True label vs Cluster (k=2)", "7_crosstab_k2.png")
    plot_evaluation()
    plot_tuning_scaler_k()
    plot_tuning_params()
    plot_tuning_stability()
    plot_crosstab("crosstab_tuned.csv", "True label vs Cluster (tuned)", "12_crosstab_tuned.png")
    print("Saved all figures in folder:", FIG_DIR)