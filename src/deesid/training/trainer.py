from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import tensorflow as tf

from src.deesid.losses import (
    reliable_clustering_loss,
    target_distribution,
    reconstruction_loss,
    latent_similarity,
    smooth_l1,
)
from src.deesid.training import (
    compute_dynamic_thresholds,
    compute_reliability_mask,
)


def train(
    model: tf.keras.Model,
    encoder: tf.keras.Model,
    optimizer: tf.keras.optimizers.Optimizer,
    X_train: np.ndarray,
    cid_matrix: np.ndarray,
    sbd_matrix: np.ndarray,
    y_train: np.ndarray | None = None,
    epochs: int = 50,
    batch_size: int = 64,
    patience: int = 10,
    save_dir: str | Path = "results/tmp",
    save_epochs: int = 5,
    flag_save: bool = True,
    n_clusters: int | None = None,
    min_delta: float = 0.01,
    evaluate_fn: Callable | None = None,
) -> dict:
    """
    Train the DEESID model using precomputed CID and SBD distance matrices.

    The training objective is:

        L = 0.1 * L_reconstruction
            + 0.1 * L_clustering
            + L_SBD
            + L_CID

    Reconstruction and similarity-preserving losses are applied to
    all samples. Clustering pseudo-supervision is applied only to
    samples classified as reliable.

    Reliability is used only as a gate for the clustering loss;
    unreliable samples remain part of every training batch and still
    contribute to reconstruction and similarity-preserving objectives.

    Parameters
    ----------
    model:
        DEESID model returning:
            reconstruction_output, clustering_output

    encoder:
        Encoder model returning the latent representation.

    optimizer:
        TensorFlow optimizer used for joint DEESID training.

    X_train:
        Training data with shape (N, T, 1).

    cid_matrix:
        Precomputed CID distance matrix with shape (N, N).

    sbd_matrix:
        Precomputed SBD distance matrix with shape (N, N).

    y_train:
        Optional ground-truth labels. These are used only by
        ``evaluate_fn`` and do not affect training.

    epochs:
        Maximum number of training epochs.

    batch_size:
        Mini-batch size.

    patience:
        Number of consecutive epochs without sufficient improvement
        in the combined CID/SBD silhouette score before stopping.

    save_dir:
        Directory for checkpoints and intermediate artifacts.

    save_epochs:
        Save intermediate artifacts every N epochs.

    flag_save:
        Whether intermediate and best-model artifacts should be saved.

    n_clusters:
        Number of clusters. If None, inferred from the model output.

    min_delta:
        Minimum improvement required in the early-stopping metric.

    evaluate_fn:
        Optional clustering-evaluation callback.

    Returns
    -------
    dict
        Training history.
    """

    # ==================================================================
    # Input conversion
    # ==================================================================
    X_train = np.asarray(X_train, dtype=np.float32)
    cid_matrix = np.asarray(cid_matrix)
    sbd_matrix = np.asarray(sbd_matrix)

    # ==================================================================
    # Input validation
    # ==================================================================
    if X_train.ndim != 3:
        raise ValueError(
            "Expected X_train with shape "
            f"(N, T, 1), got {X_train.shape}."
        )

    if X_train.shape[-1] != 1:
        raise ValueError(
            "This implementation expects univariate time series "
            f"with one channel, got shape {X_train.shape}."
        )

    n_samples = X_train.shape[0]

    if n_samples == 0:
        raise ValueError("X_train must not be empty.")

    expected_matrix_shape = (n_samples, n_samples)

    if cid_matrix.shape != expected_matrix_shape:
        raise ValueError(
            f"CID matrix has shape {cid_matrix.shape}, "
            f"expected {expected_matrix_shape}."
        )

    if sbd_matrix.shape != expected_matrix_shape:
        raise ValueError(
            f"SBD matrix has shape {sbd_matrix.shape}, "
            f"expected {expected_matrix_shape}."
        )

    if not np.all(np.isfinite(cid_matrix)):
        raise ValueError(
            "CID matrix contains non-finite values."
        )

    if not np.all(np.isfinite(sbd_matrix)):
        raise ValueError(
            "SBD matrix contains non-finite values."
        )

    if epochs < 1:
        raise ValueError("epochs must be >= 1.")

    if batch_size < 1:
        raise ValueError("batch_size must be >= 1.")

    if patience < 1:
        raise ValueError("patience must be >= 1.")

    if save_epochs < 1:
        raise ValueError("save_epochs must be >= 1.")

    if min_delta < 0:
        raise ValueError("min_delta must be >= 0.")

    if n_clusters is not None and n_clusters < 2:
        raise ValueError(
            f"n_clusters must be >= 2, got {n_clusters}."
        )

    # ==================================================================
    # Build model and infer/validate number of clusters
    # ==================================================================
    dummy_output = model(
        X_train[:1],
        training=False,
    )

    if not isinstance(dummy_output, (tuple, list)):
        raise ValueError(
            "The DEESID model must return reconstruction and "
            "clustering outputs."
        )

    if len(dummy_output) != 2:
        raise ValueError(
            "The DEESID model must return exactly two outputs: "
            "reconstruction and clustering."
        )

    reconstruction_output = dummy_output[0]
    clustering_output = dummy_output[1]

    # ------------------------------------------------------------------
    # Verify reconstruction shape
    # ------------------------------------------------------------------
    expected_reconstruction_shape = X_train[:1].shape

    if tuple(reconstruction_output.shape) != tuple(
        expected_reconstruction_shape
    ):
        raise ValueError(
            "Model reconstruction output has shape "
            f"{tuple(reconstruction_output.shape)}, expected "
            f"{tuple(expected_reconstruction_shape)}."
        )

    # ------------------------------------------------------------------
    # Infer / validate cluster count
    # ------------------------------------------------------------------
    model_n_clusters = clustering_output.shape[-1]

    if model_n_clusters is None:
        raise ValueError(
            "Unable to infer the number of clusters from "
            "the model output."
        )

    model_n_clusters = int(model_n_clusters)

    if n_clusters is None:
        n_clusters = model_n_clusters
    elif n_clusters != model_n_clusters:
        raise ValueError(
            "n_clusters does not match the model clustering output: "
            f"{n_clusters} != {model_n_clusters}."
        )

    # ==================================================================
    # Optimizer initialization
    # ==================================================================
    # Important:
    # The optimizer used here should be a fresh optimizer instance
    # for joint DEESID training, because the clustering layer introduces
    # additional trainable variables after autoencoder pretraining.
    optimizer.build(
        model.trainable_variables
    )

    # ==================================================================
    # Training state
    # ==================================================================
    index_array = np.arange(n_samples)

    best_silhouette = -np.inf
    wait_silhouette = 0
    best_weights = None
    stopped_early = False

    eps = 1e-8

    history = {
        "total_loss": [],
        "reconstruction_loss": [],
        "clustering_loss": [],
        "cid_loss": [],
        "sbd_loss": [],
        "silhouette_cid": [],
        "silhouette_sbd": [],
        "silhouette_feature": [],
        "ari": [],
        "nmi": [],
        "reliable_ratio": [],
    }

    save_dir = Path(save_dir)

    if flag_save:
        save_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    print(
        f"Training for {epochs} epochs.\n"
        f"Batch size: {batch_size}\n"
        f"Evaluating every epoch.\n"
        f"Saving every {save_epochs} epochs."
    )

    # ==================================================================
    # Main training loop
    # ==================================================================
    for epoch in range(epochs):

        epoch_total_loss = 0.0
        epoch_reconstruction_loss = 0.0
        epoch_clustering_loss = 0.0
        epoch_cid_loss = 0.0
        epoch_sbd_loss = 0.0

        num_batches = 0

        # ==============================================================
        # Current q over the complete training dataset
        # ==============================================================
        model_output = model.predict(
            X_train,
            verbose=0,
        )

        q = np.asarray(
            model_output[1],
            dtype=np.float32,
        )

        q = np.clip(
            q,
            eps,
            1.0,
        )

        q = q / np.sum(
            q,
            axis=1,
            keepdims=True,
        )

        # ==============================================================
        # DEC target distribution
        # ==============================================================
        p = target_distribution(q)

        p = np.asarray(
            p,
            dtype=np.float32,
        )

        p = np.clip(
            p,
            eps,
            1.0,
        )

        p = p / np.sum(
            p,
            axis=1,
            keepdims=True,
        )

        # ==============================================================
        # Dynamic reliability thresholds
        # ==============================================================
        beta_1, beta_2 = compute_dynamic_thresholds(
            n_clusters=n_clusters,
            epoch=epoch,
            total_epochs=epochs,
        )

        reliable_mask = compute_reliability_mask(
            q=q,
            p=p,
            beta_1=beta_1,
            beta_2=beta_2,
        )

        reliable_ratio = float(
            np.mean(reliable_mask)
        )

        history["reliable_ratio"].append(
            reliable_ratio
        )

        # ==============================================================
        # Shuffle all samples
        #
        # IMPORTANT:
        # Reliability does NOT remove samples from training.
        # It only gates the clustering loss.
        # ==============================================================
        np.random.shuffle(index_array)

        # ==============================================================
        # Mini-batch optimization
        # ==============================================================
        for batch_start in range(
            0,
            n_samples,
            batch_size,
        ):
            batch_idx = index_array[
                batch_start:
                batch_start + batch_size
            ]

            x_batch = X_train[batch_idx]

            # ----------------------------------------------------------
            # Slice precomputed distance matrices
            # ----------------------------------------------------------
            cid_batch = cid_matrix[
                np.ix_(
                    batch_idx,
                    batch_idx,
                )
            ]

            sbd_batch = sbd_matrix[
                np.ix_(
                    batch_idx,
                    batch_idx,
                )
            ]

            # ----------------------------------------------------------
            # Convert distances to similarities
            #
            # S = exp(-D / sigma)
            #
            # sigma = mean(D)
            # ----------------------------------------------------------
            cid_batch = np.maximum(
                cid_batch,
                0.0,
            )

            sbd_batch = np.maximum(
                sbd_batch,
                0.0,
            )

            cid_sigma = max(
                float(np.mean(cid_batch)),
                1e-6,
            )

            sbd_sigma = max(
                float(np.mean(sbd_batch)),
                1e-6,
            )

            sim_cid = np.exp(
                -cid_batch / cid_sigma
            ).astype(np.float32)

            sim_sbd = np.exp(
                -sbd_batch / sbd_sigma
            ).astype(np.float32)

            # ----------------------------------------------------------
            # Reliability mask for the current batch
            # ----------------------------------------------------------
            batch_reliable_mask = reliable_mask[
                batch_idx
            ]

            # ==========================================================
            # Forward pass + objective
            # ==========================================================
            with tf.GradientTape() as tape:

                reconstruction_output, clustering_output = model(
                    x_batch,
                    training=True,
                )

                z_batch = encoder(
                    x_batch,
                    training=True,
                )

                # ------------------------------------------------------
                # Similarity preservation
                # ------------------------------------------------------
                predicted_similarity = latent_similarity(
                    z_batch
                )

                sim_cid_tensor = tf.convert_to_tensor(
                    sim_cid,
                    dtype=tf.float32,
                )

                sim_sbd_tensor = tf.convert_to_tensor(
                    sim_sbd,
                    dtype=tf.float32,
                )

                loss_cid = tf.reduce_mean(
                    smooth_l1(
                        predicted_similarity,
                        sim_cid_tensor,
                    )
                )

                loss_sbd = tf.reduce_mean(
                    smooth_l1(
                        predicted_similarity,
                        sim_sbd_tensor,
                    )
                )

                # ------------------------------------------------------
                # Reconstruction
                # ------------------------------------------------------
                loss_reconstruction = reconstruction_loss(
                    x_batch,
                    reconstruction_output,
                )

                # ------------------------------------------------------
                # Reliable clustering
                #
                # Only reliable samples contribute to this loss.
                # ------------------------------------------------------
                loss_clustering = reliable_clustering_loss(
                    p=tf.convert_to_tensor(
                        p[batch_idx],
                        dtype=tf.float32,
                    ),
                    q=tf.cast(
                        clustering_output,
                        tf.float32,
                    ),
                    reliable_mask=tf.convert_to_tensor(
                        batch_reliable_mask,
                        dtype=tf.bool,
                    ),
                )

                # ------------------------------------------------------
                # Final DEESID objective
                # ------------------------------------------------------
                total_loss = (
                    0.1 * loss_reconstruction
                    + 0.1 * loss_clustering
                    + (loss_sbd + loss_cid)
                )

            # ==========================================================
            # Backpropagation
            # ==========================================================
            gradients = tape.gradient(
                total_loss,
                model.trainable_variables,
            )

            grad_var_pairs = [
                (gradient, variable)
                for gradient, variable in zip(
                    gradients,
                    model.trainable_variables,
                )
                if gradient is not None
            ]

            if grad_var_pairs:
                optimizer.apply_gradients(
                    grad_var_pairs
                )

            # ==========================================================
            # Accumulate epoch statistics
            # ==========================================================
            epoch_total_loss += float(
                total_loss.numpy()
            )

            epoch_reconstruction_loss += float(
                loss_reconstruction.numpy()
            )

            epoch_clustering_loss += float(
                loss_clustering.numpy()
            )

            epoch_cid_loss += float(
                loss_cid.numpy()
            )

            epoch_sbd_loss += float(
                loss_sbd.numpy()
            )

            num_batches += 1

        # ==============================================================
        # Average epoch losses
        # ==============================================================
        if num_batches > 0:
            epoch_total_loss /= num_batches
            epoch_reconstruction_loss /= num_batches
            epoch_clustering_loss /= num_batches
            epoch_cid_loss /= num_batches
            epoch_sbd_loss /= num_batches

        history["total_loss"].append(
            epoch_total_loss
        )

        history["reconstruction_loss"].append(
            epoch_reconstruction_loss
        )

        history["clustering_loss"].append(
            epoch_clustering_loss
        )

        history["cid_loss"].append(
            epoch_cid_loss
        )

        history["sbd_loss"].append(
            epoch_sbd_loss
        )

        # ==============================================================
        # Full-dataset evaluation
        # ==============================================================
        z_eval = encoder.predict(
            X_train,
            verbose=0,
        )

        q_eval = np.asarray(
            model.predict(
                X_train,
                verbose=0,
            )[1],
            dtype=np.float32,
        )

        q_eval = np.clip(
            q_eval,
            eps,
            1.0,
        )

        q_eval = q_eval / q_eval.sum(
            axis=1,
            keepdims=True,
        )

        p_eval = target_distribution(
            q_eval
        )

        p_pred_eval = np.argmax(
            p_eval,
            axis=1,
        )

        metrics = None
        should_stop = False

        # ==============================================================
        # Evaluation callback
        # ==============================================================
        if evaluate_fn is not None:

            metrics = evaluate_fn(
                features=z_eval,
                labels=p_pred_eval,
                y_true=None,
                cid_matrix=cid_matrix,
                sbd_matrix=sbd_matrix,
                method="DEESID",
                save=False,
            )

            history["ari"].append(
                metrics.get(
                    "ARI",
                    np.nan,
                )
            )

            history["nmi"].append(
                metrics.get(
                    "NMI",
                    np.nan,
                )
            )

            history["silhouette_cid"].append(
                metrics.get(
                    "Sil_CID",
                    np.nan,
                )
            )

            history["silhouette_sbd"].append(
                metrics.get(
                    "Sil_SBD",
                    np.nan,
                )
            )

            history["silhouette_feature"].append(
                metrics.get(
                    "Sil_Feature",
                    np.nan,
                )
            )

            # ==========================================================
            # Early stopping criterion
            #
            #     S_t = (Sil_CID + Sil_SBD) / 2
            #
            # This is the same criterion used by the final notebook.
            # ==========================================================
            sil_cid = metrics.get(
                "Sil_CID",
                np.nan,
            )

            sil_sbd = metrics.get(
                "Sil_SBD",
                np.nan,
            )

            if (
                np.isfinite(sil_cid)
                and np.isfinite(sil_sbd)
            ):
                current_silhouette = (
                    float(sil_cid)
                    + float(sil_sbd)
                ) / 2.0

                if current_silhouette > (
                    best_silhouette + min_delta
                ):
                    best_silhouette = (
                        current_silhouette
                    )

                    wait_silhouette = 0

                    best_weights = (
                        model.get_weights()
                    )

                else:
                    wait_silhouette += 1

                    if wait_silhouette >= patience:
                        should_stop = True
                        stopped_early = True

        # ==============================================================
        # Periodic checkpointing
        # ==============================================================
        if flag_save and (
            (epoch + 1) % save_epochs == 0
        ):
            np.save(
                save_dir
                / f"features_{epoch + 1}.npy",
                z_eval,
            )

            np.save(
                save_dir
                / f"cluster_assignments_{epoch + 1}.npy",
                np.asarray(
                    p_pred_eval,
                    dtype=np.int64,
                ),
            )

            model.save_weights(
                save_dir
                / (
                    f"model_weights_epoch_"
                    f"{epoch + 1}.weights.h5"
                )
            )

        # ==============================================================
        # Progress
        # ==============================================================
        print(
            f"Epoch {epoch + 1:03d}/{epochs:03d} | "
            f"Total: {epoch_total_loss:.6f} | "
            f"Recon: {epoch_reconstruction_loss:.6f} | "
            f"Cluster: {epoch_clustering_loss:.6f} | "
            f"CID: {epoch_cid_loss:.6f} | "
            f"SBD: {epoch_sbd_loss:.6f} | "
            f"Reliable: {reliable_ratio:.4f}"
        )

        # ==============================================================
        # Early stopping
        # ==============================================================
        if should_stop:
            print(
                f"Early stopping at epoch {epoch + 1}."
            )
            break

    # ==================================================================
    # Restore best model state
    # ==================================================================
    if best_weights is not None:
        model.set_weights(
            best_weights
        )

    # ==================================================================
    # Save best model
    # ==================================================================
    if flag_save and best_weights is not None:
        model.save_weights(
            save_dir / "best_model.weights.h5"
        )

    if stopped_early:
        print(
            "===== Training stopped early. "
            "Best model restored. ====="
        )
    else:
        print(
            "===== Training complete. "
            "Best model restored. ====="
        )

    return history