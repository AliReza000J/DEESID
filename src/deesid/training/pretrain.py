from __future__ import annotations

from pathlib import Path

import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.deesid.losses import reconstruction_loss
from src.deesid.losses import (
    distance_to_similarity,
    latent_similarity,
    smooth_l1,
)


def pretrain(
    autoencoder: tf.keras.Model,
    encoder: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
    X_train: np.ndarray,
    cid_matrix: np.ndarray,
    sbd_matrix: np.ndarray,
    n_clusters: int,
    history: dict,
    epochs: int = 100,
    batch_size: int = 32,
    patience: int = 3,
    save_dir: str | Path = "results/pretrain",
) -> None:
    """
    Pretrain the autoencoder using reconstruction and
    similarity-preserving objectives.

    The pretraining objective is:

        L_pretrain =
            0.1 * L_reconstruction
            + L_CID
            + L_SBD

    CID and SBD distance matrices are precomputed once and
    indexed for each mini-batch.

    Parameters
    ----------
    autoencoder:
        Autoencoder model to train.

    encoder:
        Encoder model mapping X -> latent representation.

    optimizer:
        Optimizer used to update autoencoder parameters.

    X_train:
        Training time-series data with shape
        (n_samples, n_timesteps, 1).

    cid_matrix:
        Precomputed CID distance matrix with shape (N, N).

    sbd_matrix:
        Precomputed SBD distance matrix with shape (N, N).

    n_clusters:
        Number of clusters used only for diagnostic
        KMeans silhouette evaluation.

    history:
        Dictionary storing:
            - ``pretrain_loss``
            - ``pretrain_sil``

    epochs:
        Maximum number of pretraining epochs.

    batch_size:
        Mini-batch size.

    patience:
        Number of consecutive epochs without sufficient
        improvement before early stopping.

    save_dir:
        Directory for periodic autoencoder checkpoints.
    """

    X_train = np.asarray(X_train, dtype=np.float32)
    cid_matrix = np.asarray(cid_matrix, dtype=np.float32)
    sbd_matrix = np.asarray(sbd_matrix, dtype=np.float32)

    # ---------------------------------------------------------
    # Validate X
    # ---------------------------------------------------------

    if X_train.ndim != 3:
        raise ValueError(
            "X_train must have shape "
            f"(n_samples, n_timesteps, 1), got {X_train.shape}."
        )

    if X_train.shape[-1] != 1:
        raise ValueError(
            "This implementation expects univariate time series "
            f"with one channel, got shape {X_train.shape}."
        )

    if len(X_train) == 0:
        raise ValueError("X_train must not be empty.")

    # ---------------------------------------------------------
    # Validate distance matrices
    # ---------------------------------------------------------

    n_samples = X_train.shape[0]
    expected_shape = (n_samples, n_samples)

    for name, matrix in {
        "CID": cid_matrix,
        "SBD": sbd_matrix,
    }.items():
        if matrix.shape != expected_shape:
            raise ValueError(
                f"{name} matrix has shape {matrix.shape}, "
                f"expected {expected_shape}."
            )

        if not np.isfinite(matrix).all():
            raise ValueError(
                f"{name} matrix contains NaN or infinite values."
            )

    # ---------------------------------------------------------
    # Validate training parameters
    # ---------------------------------------------------------

    if n_clusters < 2:
        raise ValueError(
            f"n_clusters must be >= 2, got {n_clusters}."
        )

    if epochs < 1:
        raise ValueError(
            f"epochs must be >= 1, got {epochs}."
        )

    if batch_size < 1:
        raise ValueError(
            f"batch_size must be >= 1, got {batch_size}."
        )

    if patience < 1:
        raise ValueError(
            f"patience must be >= 1, got {patience}."
        )

    # ---------------------------------------------------------
    # Output directory / history
    # ---------------------------------------------------------

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    history.setdefault("pretrain_loss", [])
    history.setdefault("pretrain_sil", [])

    best_train_loss = np.inf
    best_weights = None
    wait = 0
    min_delta = 1e-3

    print(
        f"[Pretrain] Autoencoder for {epochs} epochs..."
    )

    # =========================================================
    # Training loop
    # =========================================================

    for epoch in range(epochs):

        num_batches = int(
            np.ceil(len(X_train) / batch_size)
        )

        epoch_loss = 0.0
        train_losses = []

        # -----------------------------------------------------
        # Mini-batches
        # -----------------------------------------------------

        for batch_start in range(
            0,
            len(X_train),
            batch_size,
        ):

            batch_end = min(
                batch_start + batch_size,
                len(X_train),
            )

            batch_indices = np.arange(
                batch_start,
                batch_end,
            )

            batch = X_train[
                batch_indices
            ]

            # -------------------------------------------------
            # Extract precomputed pairwise distances
            # -------------------------------------------------

            cid_batch = cid_matrix[
                np.ix_(
                    batch_indices,
                    batch_indices,
                )
            ]

            sbd_batch = sbd_matrix[
                np.ix_(
                    batch_indices,
                    batch_indices,
                )
            ]

            # -------------------------------------------------
            # Forward + loss
            # -------------------------------------------------

            with tf.GradientTape() as tape:

                reconstructed = autoencoder(
                    batch,
                    training=True,
                )

                loss_reconstruction = reconstruction_loss(
                    batch,
                    reconstructed,
                )

                z = encoder(
                    batch,
                    training=True,
                )

                latent_sim = latent_similarity(z)

                # --------------------------------------------------
                # CID similarity
                # --------------------------------------------------

                sim_cid = distance_to_similarity(
                    cid_batch
                )

                # --------------------------------------------------
                # SBD similarity
                # --------------------------------------------------

                sim_sbd = distance_to_similarity(
                    sbd_batch
                )

                sim_cid_tensor = tf.convert_to_tensor(
                    sim_cid,
                    dtype=tf.float32,
                )

                sim_sbd_tensor = tf.convert_to_tensor(
                    sim_sbd,
                    dtype=tf.float32,
                )

                loss_cid = smooth_l1(
                    latent_sim,
                    sim_cid_tensor,
                )

                loss_sbd = smooth_l1(
                    latent_sim,
                    sim_sbd_tensor,
                )

                total_loss = (
                    0.1 * loss_reconstruction
                    + tf.reduce_mean(loss_cid)
                    + tf.reduce_mean(loss_sbd)
                )

            # -------------------------------------------------
            # Gradient update
            # -------------------------------------------------

            gradients = tape.gradient(
                total_loss,
                autoencoder.trainable_variables,
            )

            grad_var_pairs = [
                (gradient, variable)
                for gradient, variable in zip(
                    gradients,
                    autoencoder.trainable_variables,
                )
                if gradient is not None
            ]

            if grad_var_pairs:
                optimizer.apply_gradients(
                    grad_var_pairs
                )

            # -------------------------------------------------
            # Accumulate loss
            # -------------------------------------------------

            loss_value = float(
                total_loss.numpy()
            )

            epoch_loss += loss_value
            train_losses.append(loss_value)

        # -----------------------------------------------------
        # Epoch statistics
        # -----------------------------------------------------

        avg_loss = epoch_loss / num_batches

        history["pretrain_loss"].append(
            float(avg_loss)
        )

        avg_train_loss = float(
            np.mean(train_losses)
        )

        print(
            f"  Train Loss: {avg_train_loss:.4f}"
        )

        # =====================================================
        # Diagnostic latent-space silhouette
        # =====================================================

        if epoch % 10 == 0:

            features = encoder(
                X_train,
                training=False,
            ).numpy()

            if 2 <= n_clusters < len(features):

                temporary_labels = KMeans(
                    n_clusters=n_clusters,
                    random_state=42,
                    n_init="auto",
                ).fit_predict(features)

                if len(np.unique(temporary_labels)) > 1:

                    silhouette = silhouette_score(
                        features,
                        temporary_labels,
                    )

                else:
                    silhouette = -1.0

            else:
                silhouette = -1.0

            history["pretrain_sil"].append(
                float(silhouette)
            )

        # =====================================================
        # Early stopping
        # =====================================================

        if best_train_loss - avg_loss > min_delta:

            best_train_loss = avg_loss
            best_weights = autoencoder.get_weights()
            wait = 0

        else:

            wait += 1

            if wait >= patience:

                print(
                    "Early stopping triggered on training loss."
                )

                break

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"Pretrain Loss: {avg_loss:.6f}"
        )

        # =====================================================
        # Periodic checkpoint
        # =====================================================

        if (epoch + 1) % 10 == 0:

            checkpoint_path = (
                save_dir
                / f"ae_epoch_{epoch + 1}.weights.h5"
            )

            autoencoder.save_weights(
                checkpoint_path
            )

            print(
                f"  Saved: {checkpoint_path}"
            )

    # ---------------------------------------------------------
    # Restore save best pretraining state
    # ---------------------------------------------------------

    if best_weights is not None:
        autoencoder.set_weights(best_weights)

        best_checkpoint_path = (
        save_dir / "ae_best.weights.h5"
        )

        autoencoder.save_weights(
            best_checkpoint_path
        )

        print(
            f"[Pretrain] Best model saved: "
            f"{best_checkpoint_path}"
        )

    else:

        print(
            "[Pretrain] Warning: no best checkpoint "
            "was recorded."
        )

    print("[Pretrain] Done.")