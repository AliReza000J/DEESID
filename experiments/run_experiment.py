from __future__ import annotations

import sys
import os

project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if project_root not in sys.path:
    sys.path.insert(0, project_root)

from pathlib import Path
import json
import math

import numpy as np
import tensorflow as tf

from src.deesid.data import load_dataset
from src.deesid.distances.cache import precompute_distances
from src.deesid.models import build_lstm_autoencoder
from src.deesid.training.initialization import (
    build_deesid_model,
    initialize_deesid,
)
from src.deesid.training.pretrain import pretrain
from src.deesid.training.trainer import train
from src.deesid.evaluation.metrics import evaluate_clustering


# ============================================================
# Configuration
# ============================================================

DATASET_NAME = "pharmacy"

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")

RESULT_DIR = Path(f"results/{DATASET_NAME}")

CACHE_DIR = Path(f"cache/{DATASET_NAME}/train")

SERIES_LEN = 44
LATENT_DIM = 10
N_CLUSTERS = 4

PRETRAIN_EPOCHS = 30
TRAIN_EPOCHS = 30

BATCH_SIZE = 128

RANDOM_STATE = 42

PRETRAIN_LR = 1e-3
TRAIN_LR = 1e-3

PRETRAIN_PATIENCE = 5
TRAIN_PATIENCE = 10

# ------------------------------------------------------------
# Pretrained checkpoint
# ------------------------------------------------------------

PRETRAINED_CHECKPOINT = Path(
    # "results/pharmacy/pretrain/ae_best.weights.h5"
    "results/pharmacy/pretrain/ae_epoch_30.h5"
)

# If True, skip pretraining and load PRETRAINED_CHECKPOINT.
USE_PRETRAINED = False


# ============================================================
# Reproducibility
# ============================================================

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


# ============================================================
# Utility
# ============================================================

def save_final_outputs(
    result_dir: Path,
    latent_features: np.ndarray,
    q: np.ndarray,
    p: np.ndarray,
    labels: np.ndarray,
    cluster_centers: np.ndarray,
):
    """
    Save final model outputs required by evaluation and visualization.
    """

    result_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    np.save(
        result_dir / "features_final.npy",
        latent_features,
    )

    np.save(
        result_dir / "q_final.npy",
        q,
    )

    np.save(
        result_dir / "p_final.npy",
        p,
    )

    np.save(
        result_dir / "cluster_assignments_final.npy",
        labels,
    )

    np.save(
        result_dir / "cluster_centers_final.npy",
        cluster_centers,
    )

    print("\nSaved final outputs:")
    print(f"  {result_dir / 'features_final.npy'}")
    print(f"  {result_dir / 'q_final.npy'}")
    print(f"  {result_dir / 'p_final.npy'}")
    print(f"  {result_dir / 'cluster_assignments_final.npy'}")
    print(f"  {result_dir / 'cluster_centers_final.npy'}")

def replace_nan_with_none(obj):
    if isinstance(obj, list):
        return [replace_nan_with_none(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: replace_nan_with_none(value) for key, value in obj.items()}
    elif isinstance(obj, float) and math.isnan(obj):
        return None
    return obj


# ============================================================
# Main
# ============================================================

def main():

    print("=" * 72)
    print("DEESID End-to-End Experiment")
    print("=" * 72)

    print(f"Dataset:        {DATASET_NAME}")
    print(f"Dataset path:   {DATASET_PATH}")
    print(f"Result dir:     {RESULT_DIR}")
    print(f"Series length:  {SERIES_LEN}")
    print(f"Latent dim:     {LATENT_DIM}")
    print(f"Clusters:       {N_CLUSTERS}")
    print(f"Batch size:     {BATCH_SIZE}")
    print(f"Random state:   {RANDOM_STATE}")

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # 1. Load dataset
    # ========================================================

    print("\n" + "=" * 72)
    print("[1/8] Loading dataset")
    print("=" * 72)

    X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=True,
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"X_train dtype: {X_train.dtype}")
    print(f"X_train mean:  {X_train.mean():.6f}")
    print(f"X_train std:   {X_train.std():.6f}")

    # ========================================================
    # 2. Distance matrices
    # ========================================================

    print("\n" + "=" * 72)
    print("[2/8] Loading / computing distance matrices")
    print("=" * 72)

    dist_matrices = precompute_distances(
        X_train,
        dataset_name=DATASET_NAME,
        split="train",
    )

    cid_matrix = dist_matrices["cid"]
    sbd_matrix = dist_matrices["sbd"]
    euclidean_matrix = dist_matrices["euclidean"]

    print(f"CID shape:       {cid_matrix.shape}")
    print(f"SBD shape:       {sbd_matrix.shape}")
    print(f"Euclidean shape: {euclidean_matrix.shape}")

    # ========================================================
    # 3. Build autoencoder
    # ========================================================

    print("\n" + "=" * 72)
    print("[3/8] Building autoencoder")
    print("=" * 72)

    autoencoder, encoder, decoder = build_lstm_autoencoder(
        series_len=SERIES_LEN,
        latent_dim=LATENT_DIM,
    )

    # Build variables explicitly.
    _ = autoencoder(
        X_train[:2],
        training=False,
    )

    print(
        f"Autoencoder parameters: "
        f"{autoencoder.count_params():,}"
    )

    # ========================================================
    # 4. Pretraining / checkpoint loading
    # ========================================================

    print("\n" + "=" * 72)
    print("[4/8] Pretraining")
    print("=" * 72)

    if USE_PRETRAINED:

        checkpoint = Path(PRETRAINED_CHECKPOINT)

        if not checkpoint.exists():
            raise FileNotFoundError(
                f"Pretrained checkpoint not found: {checkpoint}"
            )

        print(
            f"Loading pretrained autoencoder weights:\n"
            f"  {checkpoint}"
        )

        # The checkpoint was saved from the autoencoder.
        
        # autoencoder.load_weights(
        #     checkpoint,
        # )
        
        encoder.load_weights(checkpoint, by_name=True)
        decoder.load_weights(checkpoint, by_name=True)

        print("Pretrained weights loaded.")

    else:

        print("Training autoencoder from scratch.")

        pretrain_optimizer = tf.keras.optimizers.Adam(
            learning_rate=PRETRAIN_LR,
        )

        pretrain_history = {}

        pretrain(
            autoencoder=autoencoder,
            encoder=encoder,
            optimizer=pretrain_optimizer,
            X_train=X_train,
            cid_matrix=cid_matrix,
            sbd_matrix=sbd_matrix,
            n_clusters=N_CLUSTERS,
            history=pretrain_history,
            epochs=PRETRAIN_EPOCHS,
            batch_size=BATCH_SIZE,
            patience=PRETRAIN_PATIENCE,
            save_dir=RESULT_DIR / "pretrain",
        )

        print("Pretraining finished.")

    # ========================================================
    # 5. Build DEESID + KMeans initialization
    # ========================================================

    print("\n" + "=" * 72)
    print("[5/8] Building DEESID and initializing cluster centers")
    print("=" * 72)

    deesid_model = build_deesid_model(
        autoencoder=autoencoder,
        encoder=encoder,
        n_clusters=N_CLUSTERS,
        alpha=1.0,
        dist_metric="eucl",
    )

    # Build all model variables before KMeans initialization.
    _ = deesid_model(
        X_train[:2],
        training=False,
    )

    cluster_centers, initial_labels, kmeans = initialize_deesid(
        model=deesid_model,
        encoder=encoder,
        X_train=X_train,
        n_clusters=N_CLUSTERS,
        random_state=RANDOM_STATE,
        n_init=10,
    )

    np.save(
        RESULT_DIR / "cluster_centers_initial.npy",
        cluster_centers,
    )

    np.save(
        RESULT_DIR / "cluster_assignments_initial.npy",
        initial_labels,
    )

    print(
        f"Latent dimension:      {cluster_centers.shape[1]}"
    )

    print(
        f"Cluster centers shape: {cluster_centers.shape}"
    )

    print(
        f"Initial cluster counts: "
        f"{np.bincount(initial_labels)}"
    )

    print(
        f"KMeans inertia:         "
        f"{kmeans.inertia_:.6f}"
    )

    # ========================================================
    # 6. Joint DEESID training
    # ========================================================

    print("\n" + "=" * 72)
    print("[6/8] Joint DEESID training")
    print("=" * 72)

    # IMPORTANT:
    # Use a fresh optimizer.
    train_optimizer = tf.keras.optimizers.Adam(
        learning_rate=TRAIN_LR,
    )

    history = train(
        model=deesid_model,
        encoder=encoder,
        optimizer=train_optimizer,
        X_train=X_train,
        cid_matrix=cid_matrix,
        sbd_matrix=sbd_matrix,
        y_train=None,
        epochs=TRAIN_EPOCHS,
        batch_size=BATCH_SIZE,
        patience=TRAIN_PATIENCE,
        save_dir=RESULT_DIR,
        save_epochs=5,
        flag_save=True,
        n_clusters=N_CLUSTERS,
        min_delta=0.01,
        evaluate_fn=evaluate_clustering,
    )
    cleaned_history = replace_nan_with_none(history)

    with open(
        RESULT_DIR / "history.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            cleaned_history,
            f,
            indent=2,
        )

    print("\nJoint training finished.")

    # ========================================================
    # 7. Final inference
    # ========================================================

    print("\n" + "=" * 72)
    print("[7/8] Final inference")
    print("=" * 72)

    _, q = deesid_model.predict(
        X_train,
        verbose=0,
    )

    latent_features = encoder.predict(
        X_train,
        verbose=0,
    )

    clustering_layer = deesid_model.get_layer("TSClustering")
    
    final_cluster_centers = (
        clustering_layer.cluster_centers
        .numpy()
        .astype(np.float32)
    )

    # --------------------------------------------------------
    # DEC target distribution
    # --------------------------------------------------------

    q = np.asarray(q, dtype=np.float32)

    # Same DEC target-distribution logic used during training.
    q_safe = np.clip(q, 1e-8, 1.0)
    q_safe = q_safe / q_safe.sum(
        axis=1,
        keepdims=True,
    )

    weight = (
        q_safe ** 2
        / q_safe.sum(axis=0, keepdims=True)
    )

    p = weight / weight.sum(
        axis=1,
        keepdims=True,
    )

    labels = np.argmax(
        p,
        axis=1,
    ).astype(np.int64)

    print(
        f"Latent features shape: {latent_features.shape}"
    )

    print(
        f"Q shape:               {q.shape}"
    )

    print(
        f"P shape:               {p.shape}"
    )

    print(
        f"Cluster assignments:   {labels.shape}"
    )

    print(
        f"Final cluster counts:  {np.bincount(labels)}"
    )

    # --------------------------------------------------------
    # Save final outputs
    # --------------------------------------------------------

    save_final_outputs(
        result_dir=RESULT_DIR,
        latent_features=latent_features,
        q=q,
        p=p,
        labels=labels,
        cluster_centers=final_cluster_centers,
    )

    # ========================================================
    # 8. Evaluation
    # ========================================================

    print("\n" + "=" * 72)
    print("[8/8] Evaluation")
    print("=" * 72)

    eval_results = evaluate_clustering(
        features=latent_features,
        labels=labels,
        cid_matrix=cid_matrix,
        sbd_matrix=sbd_matrix,
        euclidean_matrix=euclidean_matrix,
        y_true=None,
        method="Proposed DEESID",
        save=True,
        save_path=RESULT_DIR / "eval.json",
    )

    print("\n" + "-" * 50)
    print("Final clustering results")
    print("-" * 50)

    print(
        f"Silhouette (CID):     "
        f"{eval_results['Sil_CID']:.4f}"
    )

    print(
        f"Silhouette (SBD):     "
        f"{eval_results['Sil_SBD']:.4f}"
    )

    print(
        f"Silhouette (Euclid):  "
        f"{eval_results['Sil_EUCL']:.4f}"
    )

    print(
        f"Silhouette (Feature): "
        f"{eval_results['Sil_Feature']:.4f}"
    )

    print(
        f"Calinski-Harabasz:    "
        f"{eval_results['CH_Score']:.4f}"
    )

    print("\n" + "=" * 72)
    print("Experiment finished successfully.")
    print("=" * 72)


if __name__ == "__main__":
    main()