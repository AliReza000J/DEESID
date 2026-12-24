from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.manifold import TSNE
import umap.umap_ as umap

from src.deesid.data.loader import load_dataset

# =====================================================================
# 1. UMAP & t-SNE Visualization Function
# =====================================================================
def plot_tsne_umap(features, labels, n_clusters, method_name="DEESID"):
    """
    Plots t-SNE and UMAP representations of the data side-by-side.
    """
    print("Calculating t-SNE...")
    tsne = TSNE(n_components=2, random_state=42)
    tsne_results = tsne.fit_transform(features)
    
    print("Calculating UMAP...")
    reducer = umap.UMAP(n_components=2, random_state=42)
    umap_results = reducer.fit_transform(features)
    
    sns.set_style("whitegrid")
    palette = sns.color_palette("tab10", n_clusters)
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 6), dpi=300)
    
    # Plot t-SNE
    sns.scatterplot(
        x=tsne_results[:, 0], y=tsne_results[:, 1],
        hue=labels, palette=palette,
        ax=axes[0], legend='full', alpha=0.7, s=20
    )
    axes[0].set_title(f"t-SNE Visualization - {method_name}", fontweight='bold')
    axes[0].set_xlabel("t-SNE 1")
    axes[0].set_ylabel("t-SNE 2")
    
    # Plot UMAP
    sns.scatterplot(
        x=umap_results[:, 0], y=umap_results[:, 1],
        hue=labels, palette=palette,
        ax=axes[1], legend='full', alpha=0.7, s=20
    )
    axes[1].set_title(f"UMAP Visualization - {method_name}", fontweight='bold')
    axes[1].set_xlabel("UMAP 1")
    axes[1].set_ylabel("UMAP 2")
    
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/tsne_umap_{method_name.replace(' ', '_')}.pdf", bbox_inches='tight')
    plt.show()

# =====================================================================
# 2. Cluster Prototypes & Centroid Comparison Function
# =====================================================================
def plot_cluster_prototypes(X, labels, n_clusters, method_name="Proposed DEESID", save_path=None):
    
    sns.set_style("whitegrid")
    palette = sns.color_palette("tab10", n_clusters)

    # --- FIRST FIGURE: Independent subplots for each cluster ---
    fig, axes = plt.subplots(
        1, n_clusters, 
        figsize=(5 * n_clusters, 4), 
        dpi=300, sharey=False
    )

    if n_clusters == 1:
        axes = [axes]

    # Handle multivariate input (taking the first channel)
    if len(X.shape) == 3:
        X_plot = X[:, :, 0]
    else:
        X_plot = X

    centroids = [] # To store for the second plot

    for k in range(n_clusters):
        ax = axes[k]
        cluster_samples = X_plot[labels == k]

        if len(cluster_samples) == 0:
            ax.set_title(f"Cluster {k+1}\n(No Samples)")
            # Append a dummy centroid (zeros) to maintain indexing for empty clusters
            centroids.append(np.zeros(X_plot.shape[1]))
            continue

        num_to_plot = min(5, len(cluster_samples))
        idx_to_plot = np.random.choice(len(cluster_samples), num_to_plot, replace=False)

        for i in idx_to_plot:
            ax.plot(cluster_samples[i], color=palette[k], alpha=0.12, linewidth=0.8)

        mean_series = np.mean(cluster_samples, axis=0)
        std_series = np.std(cluster_samples, axis=0)
        centroids.append(mean_series)

        ax.plot(mean_series, color=palette[k], linewidth=3, label="Prototype", zorder=10)
        ax.fill_between(
            range(len(mean_series)),
            mean_series - std_series,
            mean_series + std_series,
            color=palette[k], alpha=0.25
        )

        y_min = np.min(cluster_samples)
        y_max = np.max(cluster_samples)
        padding = 0.1 * (y_max - y_min + 1e-8)
        ax.set_ylim(y_min - padding, y_max + padding)

        ax.set_title(f"Cluster {k+1}\n(n={len(cluster_samples)})", fontsize=12, fontweight="bold")
        ax.set_xlabel("Time Steps")
        if k == 0:
            ax.set_ylabel("Value")
        ax.grid(True, linestyle="--", alpha=0.4)

    plt.suptitle(f"Cluster Prototypes — {method_name}", fontsize=16, fontweight="bold", y=1.05)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, bbox_inches="tight")
    else:
        plt.savefig(f"{RESULT_DIR}/prototypes_{method_name.replace(' ', '_')}.pdf", bbox_inches="tight")
    plt.show()

    # --- SECOND FIGURE: Compare all centroids together ---
    plt.figure(figsize=(8, 5), dpi=300)

    for k, centroid in enumerate(centroids):
        # Skip if centroid is all zeros (empty cluster case handled above)
        if np.all(centroid == 0) and len(X_plot[labels == k]) == 0:
            continue
            
        plt.plot(
            centroid,
            linewidth=2,
            color=palette[k],
            label=f"Cluster {k+1}"
        )

    plt.title(f"Centroid Comparison Together — {method_name}", fontsize=15, fontweight="bold")
    plt.xlabel("Time Steps")
    plt.ylabel("Value")
    plt.legend()
    plt.grid(True, linestyle="--", alpha=0.5)
    sns.despine()
    
    plt.tight_layout()
    plt.savefig(f"{RESULT_DIR}/centroids_together_{method_name.replace(' ', '_')}.pdf", bbox_inches="tight")
    plt.show()


# =====================================================================
# 3. Execution & Data Loading (Replace Capitals with your data)
# =====================================================================

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")
RESULT_DIR = Path("results/pharmacy")
SERIES_LEN = 44

# Load cluster assignments
LABELS = np.load(RESULT_DIR / "cluster_assignments_final.npy")

# Number of clusters can be inferred from labels or hardcoded
N_CLUSTERS = len(np.unique(LABELS)) 

# Raw time-series data (used for prototypes)
# Shape should be (Num_Samples, Time_Steps, Channels)
X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=False
    )
X_RAW  = X_train.astype('float')

# Features used in UMAP/t-SNE. 
# Shape should be (Num_Samples, Feature_Dim)
LATENT_FEATURES = np.load(RESULT_DIR / "features_final.npy")

METHOD_NAME = "Proposed DEESID"

# Run UMAP and t-SNE
plot_tsne_umap(LATENT_FEATURES, LABELS, N_CLUSTERS, method_name=METHOD_NAME)

# Run Prototype Plotter (Generates both independent subplots and the "Together" plot)
plot_cluster_prototypes(
    X_RAW, 
    LABELS, 
    N_CLUSTERS, 
    method_name=METHOD_NAME
)
