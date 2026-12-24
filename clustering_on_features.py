import numpy as np

from pathlib import Path
from sklearn.cluster import AgglomerativeClustering, SpectralClustering
from sklearn.metrics import pairwise_distances

from src.deesid.data.loader import load_dataset
from plot_results import plot_cluster_prototypes, plot_tsne_umap
from src.deesid.evaluation.metrics import evaluate_clustering

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")
RESULT_DIR = Path("results/pharmacy")
CACHE_DIR = Path("cache/pharmacy/train")

SERIES_LEN = 44

print("Loading features and labels...")
LATENT_FEATURES = np.load(RESULT_DIR / "features_pretrained.npy").astype(np.float64)

print("Loading distance matrices (CID, SBD, Euclidean)...")
cid_mat = np.load(CACHE_DIR / "cid.npy").astype(np.float64)
sbd_mat = np.load(CACHE_DIR / "sbd.npy").astype(np.float64)
euclidean_mat = np.load(CACHE_DIR / "euclidean.npy").astype(np.float64)

np.fill_diagonal(cid_mat, 0)
np.fill_diagonal(sbd_mat, 0)
np.fill_diagonal(euclidean_mat, 0)

N_CLUSTERS = 4

# Raw time-series data (used for prototypes)
# Shape should be (Num_Samples, Time_Steps, Channels)
X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=False
    )
X_RAW  = X_train.astype('float')

data_path = "results/pharmacy/features_final.npy"
X = np.load(data_path)
print(f"Data loaded successfully. Shape: {X.shape}")


# ==========================================
# 1. K-Medoids
# ==========================================
# print("\n--- Running K-Medoids (Euclidean) ---")
# initial_medoids = random.sample(range(len(X)), K)

# kmedoids_inst = kmedoids(euclidean_mat, initial_medoids, data_type='distance_matrix')
# kmedoids_inst.process()

# clusters = kmedoids_inst.get_clusters()
# labels_kmedoids = np.zeros(len(X), dtype=int)
# for cluster_id, point_indices in enumerate(clusters):
#     labels_kmedoids[point_indices] = cluster_id
# print("K-Medoids finished. Evaluating...")

# eval_kmedoids = evaluate_clustering(
#     features=X,
#     labels=labels_kmedoids,
#     cid_matrix=None,
#     sbd_matrix=None,      
#     euclidean_matrix=None,
#     y_true=None,
#     method="K-Medoids",
#     save=True,
#     save_path=RESULT_DIR / "eval_kmedoids.json"
# )
# print("K-Medoids Eval Results:", eval_kmedoids)

# ==========================================
# 2. Hierarchical Clustering (Ward)
# ==========================================
print("\n--- Running Hierarchical Clustering (Ward) ---")
hc_ward = AgglomerativeClustering(n_clusters=N_CLUSTERS, metric='euclidean', linkage='ward')
labels_ward = hc_ward.fit_predict(X)

eval_ward = evaluate_clustering(
    features=X, labels=labels_ward, cid_matrix=cid_mat, sbd_matrix=sbd_mat,
    euclidean_matrix=euclidean_mat, y_true=None, method="HC-Ward",
    save=True, save_path=RESULT_DIR / "eval_ward.json"
)
plot_tsne_umap(X, labels_ward, N_CLUSTERS, method_name="HC-Ward")
plot_cluster_prototypes(X_RAW, labels_ward, N_CLUSTERS, method_name="HC-Ward")

# ==========================================
# 3. Hierarchical Clustering (Average)
# ==========================================
print("\n--- Running Hierarchical Clustering (Average) ---")
hc_avg = AgglomerativeClustering(n_clusters=N_CLUSTERS, metric='euclidean', linkage='average')
labels_avg = hc_avg.fit_predict(X)

eval_avg = evaluate_clustering(
    features=X, labels=labels_avg, cid_matrix=cid_mat, sbd_matrix=sbd_mat,
    euclidean_matrix=euclidean_mat, y_true=None, method="HC-Average",
    save=True, save_path=RESULT_DIR / "eval_average.json"
)
plot_tsne_umap(X, labels_avg, N_CLUSTERS, method_name="HC-Average")
plot_cluster_prototypes(X_RAW, labels_avg, N_CLUSTERS, method_name="HC-Average")

# ==========================================
# 4. Hierarchical Clustering (Complete)
# ==========================================
print("\n--- Running Hierarchical Clustering (Complete) ---")
hc_comp = AgglomerativeClustering(n_clusters=N_CLUSTERS, metric='euclidean', linkage='complete')
labels_comp = hc_comp.fit_predict(X)

eval_comp = evaluate_clustering(
    features=X, labels=labels_comp, cid_matrix=cid_mat, sbd_matrix=sbd_mat,
    euclidean_matrix=euclidean_mat, y_true=None, method="HC-Complete",
    save=True, save_path=RESULT_DIR / "eval_complete.json"
)
plot_tsne_umap(X, labels_comp, N_CLUSTERS, method_name="HC-Complete")
plot_cluster_prototypes(X_RAW, labels_comp, N_CLUSTERS, method_name="HC-Complete")

# ==========================================
# 5. Spectral Clustering
# ==========================================
print("\n--- Running Spectral Clustering ---")
spectral = SpectralClustering(n_clusters=N_CLUSTERS, affinity='nearest_neighbors', random_state=42)
labels_spectral = spectral.fit_predict(X)

eval_spectral = evaluate_clustering(
    features=X, labels=labels_spectral, cid_matrix=cid_mat, sbd_matrix=sbd_mat,
    euclidean_matrix=euclidean_mat, y_true=None, method="Spectral",
    save=True, save_path=RESULT_DIR / "eval_spectral.json"
)
plot_tsne_umap(X, labels_spectral, N_CLUSTERS, method_name="Spectral")
plot_cluster_prototypes(X_RAW, labels_spectral, N_CLUSTERS, method_name="Spectral")
