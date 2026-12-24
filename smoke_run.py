from __future__ import annotations

from pathlib import Path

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


# ============================================================
# Configuration
# ============================================================

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")

RESULT_DIR = Path("results/smoke_pharmacy")

SERIES_LEN = 44
LATENT_DIM = 10
N_CLUSTERS = 4

PRETRAIN_EPOCHS = 30
TRAIN_EPOCHS = 30

BATCH_SIZE = 128

RANDOM_STATE = 42

# Keep the optimizer simple and explicit for this first run.
PRETRAIN_LR = 1e-3
TRAIN_LR = 1e-3


# ============================================================
# Reproducibility
# ============================================================

np.random.seed(RANDOM_STATE)
tf.random.set_seed(RANDOM_STATE)


def main():

    print("=" * 70)
    print("DEESID Pharmacy End-to-End Smoke Run")
    print("=" * 70)

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ========================================================
    # 1. Load dataset
    # ========================================================

    print("\n[1/6] Loading dataset...")

    X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=True
    )

    print(f"X_train shape: {X_train.shape}")
    print(f"X_train dtype: {X_train.dtype}")

    # ========================================================
    # 2. Distance matrices
    # ========================================================

    print("\n[2/6] Loading / computing distance matrices...")

    dist_matrices = precompute_distances(
        X_train,
        dataset_name="pharmacy",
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

    print("\n[3/6] Building autoencoder...")

    autoencoder, encoder, _ = build_lstm_autoencoder(
        series_len=SERIES_LEN,
        latent_dim=LATENT_DIM,
    )

    # ========================================================
    # 4. Pretraining
    # ========================================================

    print("\n[4/6] Pretraining...")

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
        patience=5,
        save_dir=RESULT_DIR / "pretrain",
    )

    print("\nPretraining finished.")

    # ========================================================
    # 5. Build DEESID + KMeans initialization
    # ========================================================

    print("\n[5/6] Initializing DEESID...")

    deesid_model = build_deesid_model(
        autoencoder=autoencoder,
        encoder=encoder,
        n_clusters=N_CLUSTERS,
        alpha=1.0,
        dist_metric="eucl",
    )

    # Build all variables before initialization.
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

    print(f"Latent dimension:       {cluster_centers.shape[1]}")
    print(f"Cluster centers shape:  {cluster_centers.shape}")
    print(f"Initial cluster counts: {np.bincount(initial_labels)}")
    print(f"KMeans inertia:         {kmeans.inertia_:.6f}")

    # ========================================================
    # 6. Joint DEESID training
    # ========================================================

    print("\n[6/6] Joint DEESID training...")

    # IMPORTANT:
    # Fresh optimizer. Do not reuse the pretraining optimizer.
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
        patience=10,
        save_dir=RESULT_DIR,
        save_epochs=5,
        flag_save=True,
        n_clusters=N_CLUSTERS,
        min_delta=0.01,
        evaluate_fn=None,
    )

    # ========================================================
    # Final summary
    # ========================================================

    print("\n" + "=" * 70)
    print("Smoke run finished.")
    print("=" * 70)

    print(f"Total epochs recorded: {len(history['total_loss'])}")

    if history["total_loss"]:
        print(
            f"Initial total loss: "
            f"{history['total_loss'][0]:.6f}"
        )

        print(
            f"Final total loss:   "
            f"{history['total_loss'][-1]:.6f}"
        )

        print(
            f"Initial recon loss: "
            f"{history['reconstruction_loss'][0]:.6f}"
        )

        print(
            f"Final recon loss:   "
            f"{history['reconstruction_loss'][-1]:.6f}"
        )

        print(
            f"Initial cluster loss: "
            f"{history['clustering_loss'][0]:.6f}"
        )

        print(
            f"Final cluster loss:   "
            f"{history['clustering_loss'][-1]:.6f}"
        )

        print(
            f"Initial CID loss: "
            f"{history['cid_loss'][0]:.6f}"
        )

        print(
            f"Final CID loss:   "
            f"{history['cid_loss'][-1]:.6f}"
        )

    if history.get("reliable_ratio"):
        print(
            f"Initial reliable ratio: "
            f"{history['reliable_ratio'][0]:.4f}"
        )

        print(
            f"Final reliable ratio:   "
            f"{history['reliable_ratio'][-1]:.4f}"
        )


if __name__ == "__main__":
    main()