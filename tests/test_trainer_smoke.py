from pathlib import Path

import numpy as np
import tensorflow as tf

from src.deesid.models import build_lstm_autoencoder
from src.deesid.models.clustering import TSClusteringLayer
from src.deesid.training.trainer import train


def test_trainer_smoke(tmp_path):
    rng = np.random.default_rng(42)

    n_samples = 24
    series_len = 44
    latent_dim = 10
    n_clusters = 4
    batch_size = 8

    # --------------------------------------------------------------
    # Synthetic time-series data
    # --------------------------------------------------------------
    X_train = rng.normal(
        size=(n_samples, series_len, 1)
    ).astype(np.float32)

    # --------------------------------------------------------------
    # Synthetic symmetric distance matrices
    # --------------------------------------------------------------
    base = rng.uniform(
        0.0,
        1.0,
        size=(n_samples, n_samples),
    ).astype(np.float32)

    cid_matrix = (base + base.T) / 2.0
    sbd_matrix = (base + base.T) / 2.0

    np.fill_diagonal(cid_matrix, 0.0)
    np.fill_diagonal(sbd_matrix, 0.0)

    # --------------------------------------------------------------
    # Build autoencoder
    # --------------------------------------------------------------
    autoencoder, encoder, decoder = build_lstm_autoencoder(
        series_len=series_len,
        latent_dim=latent_dim,
    )

    # --------------------------------------------------------------
    # Add clustering layer
    # --------------------------------------------------------------
    clustering_layer = TSClusteringLayer(
        n_clusters=n_clusters,
    )

    clustering_output = clustering_layer(
        encoder.output
    )

    model = tf.keras.Model(
        inputs=encoder.input,
        outputs=[
            autoencoder.output,
            clustering_output,
        ],
        name="DEESID",
    )

    # --------------------------------------------------------------
    # Initialize cluster centers
    # --------------------------------------------------------------
    z = encoder.predict(
        X_train,
        verbose=0,
    )

    clustering_layer.set_weights(
        [
            rng.normal(
                size=(n_clusters, latent_dim)
            ).astype(np.float32)
        ]
    )

    # --------------------------------------------------------------
    # Optimizer
    # --------------------------------------------------------------
    optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-3
    )

    # --------------------------------------------------------------
    # Evaluation callback
    # --------------------------------------------------------------
    def evaluate_fn(
        features,
        labels,
        y_true,
        cid_matrix,
        sbd_matrix,
    ):
        # Minimal smoke-test callback.
        # We deliberately avoid depending on the full metric pipeline.
        assert features.shape == (
            n_samples,
            latent_dim,
        )

        assert labels.shape == (
            n_samples,
        )

        assert cid_matrix.shape == (
            n_samples,
            n_samples,
        )

        assert sbd_matrix.shape == (
            n_samples,
            n_samples,
        )

        return {
            "Sil_CID": 0.1,
            "Sil_SBD": 0.1,
            "Sil_Feature": 0.1,
            "ARI": np.nan,
            "NMI": np.nan,
        }

    # --------------------------------------------------------------
    # Train
    # --------------------------------------------------------------
    history = train(
        model=model,
        encoder=encoder,
        optimizer=optimizer,
        X_train=X_train,
        cid_matrix=cid_matrix,
        sbd_matrix=sbd_matrix,
        y_train=None,
        epochs=2,
        batch_size=batch_size,
        patience=5,
        save_dir=tmp_path,
        save_epochs=1,
        flag_save=True,
        n_clusters=n_clusters,
        min_delta=0.01,
        evaluate_fn=evaluate_fn,
    )

    # --------------------------------------------------------------
    # History checks
    # --------------------------------------------------------------
    assert len(history["total_loss"]) >= 1
    assert len(history["reconstruction_loss"]) >= 1
    assert len(history["clustering_loss"]) >= 1
    assert len(history["cid_loss"]) >= 1
    assert len(history["sbd_loss"]) >= 1
    assert len(history["reliable_ratio"]) >= 1

    # --------------------------------------------------------------
    # Numerical checks
    # --------------------------------------------------------------
    for key in (
        "total_loss",
        "reconstruction_loss",
        "clustering_loss",
        "cid_loss",
        "sbd_loss",
        "reliable_ratio",
    ):
        values = np.asarray(history[key], dtype=np.float64)

        assert np.all(
            np.isfinite(values)
        ), f"Non-finite values found in {key}."

    # --------------------------------------------------------------
    # Check that checkpoints were created
    # --------------------------------------------------------------
    assert (Path(tmp_path) / "features_1.npy").exists()
    assert (Path(tmp_path) / "cluster_assignments_1.npy").exists()
    assert (Path(tmp_path) / "model_weights_epoch_1.weights.h5").exists()