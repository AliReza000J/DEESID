import numpy as np
from pathlib import Path

from src.deesid.evaluation.metrics import evaluate_clustering


RESULT_DIR = Path("results/pharmacy")
CACHE_DIR = Path("cache/pharmacy/train")

print("Loading features and labels...")
LATENT_FEATURES = np.load(RESULT_DIR / "features_final.npy")
LABELS = np.load(RESULT_DIR / "cluster_assignments_final.npy")

print("Loading distance matrices (CID, SBD, Euclidean)...")
cid_mat = np.load(CACHE_DIR / "cid.npy")
sbd_mat = np.load(CACHE_DIR / "sbd.npy")
euclidean_mat = np.load(CACHE_DIR / "euclidean.npy")

np.fill_diagonal(cid_mat, 0)
np.fill_diagonal(sbd_mat, 0)
np.fill_diagonal(euclidean_mat, 0)

print("Calculating internal metrics...")
eval_results = evaluate_clustering(
    features=LATENT_FEATURES,
    labels=LABELS,
    cid_matrix=cid_mat,
    sbd_matrix=sbd_mat,
    euclidean_matrix=euclidean_mat,
    y_true=None,
    method="Proposed DEESID",
    save=True,
    save_path=RESULT_DIR / "eval.json",
)

print("\n" + "="*40)
print(f"Results for Method: {eval_results['Method']}")
print("="*40)
print(f"Silhouette (CID):     {eval_results['Sil_CID']:.4f}")
print(f"Silhouette (SBD):     {eval_results['Sil_SBD']:.4f}")
print(f"Silhouette (Euclid):  {eval_results['Sil_EUCL']:.4f}")
print(f"Silhouette (Feature): {eval_results['Sil_Feature']:.4f}")
print(f"Calinski-Harabasz:    {eval_results['CH_Score']:.2f}")
print("="*40)
