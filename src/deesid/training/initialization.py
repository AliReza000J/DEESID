from __future__ import annotations

import numpy as np
import tensorflow as tf
from sklearn.cluster import KMeans

from src.deesid.models import TSClusteringLayer


def build_deesid_model(
    autoencoder: tf.keras.Model,
    encoder: tf.keras.Model,
    n_clusters: int,
    alpha: float = 1.0,
    dist_metric: str = "eucl",
) -> tf.keras.Model:
    """
    Build the joint DEESID model from a pretrained autoencoder and encoder.

    The resulting model has two outputs:

    1. reconstructed time series
    2. soft cluster assignments q

    Parameters
    ----------
    autoencoder:
        Autoencoder containing the pretrained encoder and decoder.
    encoder:
        Encoder corresponding to the autoencoder.
    n_clusters:
        Number of clusters.
    alpha:
        Student's t-distribution parameter used by TSClusteringLayer.
    dist_metric:
        Distance metric used by TSClusteringLayer.

    Returns
    -------
    tf.keras.Model
        Joint DEESID model with outputs:
        [reconstruction, q].
    """

    if not isinstance(autoencoder, tf.keras.Model):
        raise TypeError("autoencoder must be a tf.keras.Model.")

    if not isinstance(encoder, tf.keras.Model):
        raise TypeError("encoder must be a tf.keras.Model.")

    if n_clusters < 2:
        raise ValueError(
            f"n_clusters must be at least 2, got {n_clusters}."
        )

    if alpha <= 0:
        raise ValueError(
            f"alpha must be positive, got {alpha}."
        )

    if dist_metric != "eucl":
        raise ValueError(
            "The current TSClusteringLayer supports only "
            "'eucl' for the final method."
        )

    # ---------------------------------------------------------
    # Make sure the encoder is connected to the same input
    # space as the autoencoder.
    # ---------------------------------------------------------

    if autoencoder.input_shape != encoder.input_shape:
        raise ValueError(
            "autoencoder and encoder input shapes do not match: "
            f"{autoencoder.input_shape} vs {encoder.input_shape}."
        )

    # ---------------------------------------------------------
    # Clustering layer operates directly on latent features.
    # ---------------------------------------------------------

    clustering_layer = TSClusteringLayer(
        n_clusters=n_clusters,
        alpha=alpha,
        dist_metric=dist_metric,
        name="TSClustering",
    )(encoder.output)

    # ---------------------------------------------------------
    # Joint DEESID model
    #
    # Output 0: reconstruction
    # Output 1: soft assignments q
    # ---------------------------------------------------------

    model = tf.keras.Model(
        inputs=autoencoder.input,
        outputs=[
            autoencoder.output,
            clustering_layer,
        ],
        name="DEESID",
    )

    return model


def initialize_cluster_centers(
    encoder: tf.keras.Model,
    X_train: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, KMeans]:
    """
    Initialize clustering centers using K-Means in latent space.

    Parameters
    ----------
    encoder:
        Pretrained encoder.
    X_train:
        Training data with shape (N, T, 1).
    n_clusters:
        Number of clusters.
    random_state:
        Random seed for reproducible K-Means initialization.
    n_init:
        Number of K-Means initializations.

    Returns
    -------
    cluster_centers:
        K-Means centers with shape (n_clusters, latent_dim).
    cluster_labels:
        Initial hard assignments produced by K-Means.
    kmeans:
        Fitted KMeans estimator.

    Notes
    -----
    K-Means is used only to initialize the embedded cluster
    centers. These centers are subsequently trainable in the
    joint DEESID model.
    """

    X_train = np.asarray(X_train)

    # ---------------------------------------------------------
    # Validate input
    # ---------------------------------------------------------

    if X_train.ndim != 3:
        raise ValueError(
            "X_train must have shape (N, T, 1), "
            f"got {X_train.shape}."
        )

    if X_train.shape[2] != 1:
        raise ValueError(
            "The current method expects univariate time series "
            f"with shape (N, T, 1), got {X_train.shape}."
        )

    if X_train.shape[0] == 0:
        raise ValueError("X_train must not be empty.")

    if n_clusters < 2:
        raise ValueError(
            f"n_clusters must be at least 2, got {n_clusters}."
        )

    if n_clusters >= X_train.shape[0]:
        raise ValueError(
            "n_clusters must be smaller than the number of "
            f"samples ({X_train.shape[0]})."
        )

    if n_init <= 0:
        raise ValueError(
            f"n_init must be positive, got {n_init}."
        )

    # ---------------------------------------------------------
    # Extract latent representation
    #
    # IMPORTANT:
    # training=False because initialization must use the
    # pretrained representation deterministically.
    # ---------------------------------------------------------

    features = encoder(
        X_train,
        training=False,
    ).numpy()

    if features.ndim != 2:
        raise ValueError(
            "Encoder output must have shape (N, latent_dim), "
            f"got {features.shape}."
        )

    if not np.isfinite(features).all():
        raise ValueError(
            "Encoder produced NaN or infinite latent features."
        )

    # ---------------------------------------------------------
    # K-Means initialization
    # ---------------------------------------------------------

    kmeans = KMeans(
        n_clusters=n_clusters,
        n_init=n_init,
        random_state=random_state,
    )

    cluster_labels = kmeans.fit_predict(features)

    cluster_centers = np.asarray(
        kmeans.cluster_centers_,
        dtype=np.float32,
    )

    # ---------------------------------------------------------
    # Final validation
    # ---------------------------------------------------------

    if cluster_centers.shape != (
        n_clusters,
        features.shape[1],
    ):
        raise RuntimeError(
            "Unexpected cluster-center shape: "
            f"{cluster_centers.shape}."
        )

    if not np.isfinite(cluster_centers).all():
        raise RuntimeError(
            "K-Means produced NaN or infinite cluster centers."
        )

    return (
        cluster_centers,
        cluster_labels,
        kmeans,
    )


def set_cluster_centers(
    model: tf.keras.Model,
    cluster_centers: np.ndarray,
) -> None:
    """
    Set K-Means cluster centers in the TSClustering layer.

    Parameters
    ----------
    model:
        Joint DEESID model containing a layer named 'TSClustering'.
    cluster_centers:
        Array with shape (n_clusters, latent_dim).
    """

    cluster_centers = np.asarray(
        cluster_centers,
        dtype=np.float32,
    )

    if cluster_centers.ndim != 2:
        raise ValueError(
            "cluster_centers must be a 2D array, "
            f"got {cluster_centers.shape}."
        )

    if not np.isfinite(cluster_centers).all():
        raise ValueError(
            "cluster_centers contains NaN or infinite values."
        )

    try:
        clustering_layer = model.get_layer(
            name="TSClustering"
        )
    except ValueError as exc:
        raise ValueError(
            "Model does not contain a 'TSClustering' layer."
        ) from exc

    expected_shape = clustering_layer.cluster_centers.shape

    if tuple(cluster_centers.shape) != tuple(expected_shape):
        raise ValueError(
            "Cluster-center shape mismatch: "
            f"expected {tuple(expected_shape)}, "
            f"got {cluster_centers.shape}."
        )

    clustering_layer.set_weights(
        [cluster_centers]
    )


def initialize_deesid(
    model: tf.keras.Model,
    encoder: tf.keras.Model,
    X_train: np.ndarray,
    n_clusters: int,
    random_state: int = 42,
    n_init: int = 10,
) -> tuple[np.ndarray, np.ndarray, KMeans]:
    """
    Run the complete DEESID cluster initialization procedure.

    This performs:

        pretrained encoder
            ↓
        latent representation Z
            ↓
        K-Means
            ↓
        cluster centers
            ↓
        TSClustering layer

    Returns
    -------
    cluster_centers:
        Initialized trainable centers.
    cluster_labels:
        Initial K-Means assignments.
    kmeans:
        Fitted KMeans estimator.
    """

    cluster_centers, cluster_labels, kmeans = (
        initialize_cluster_centers(
            encoder=encoder,
            X_train=X_train,
            n_clusters=n_clusters,
            random_state=random_state,
            n_init=n_init,
        )
    )

    set_cluster_centers(
        model=model,
        cluster_centers=cluster_centers,
    )

    return (
        cluster_centers,
        cluster_labels,
        kmeans,
    )