from pathlib import Path

import numpy as np

from src.deesid.data import load_dataset
from src.deesid.models import build_lstm_autoencoder
from src.deesid.training.initialization import (
    build_deesid_model,
    initialize_deesid,
)


def test_initialization_pharmacy():
    # ---------------------------------------------------------
    # Load pharmacy dataset
    # ---------------------------------------------------------

    dataset_path = Path("data/raw/pharmacyWeekly2.csv")

    X = load_dataset(
        dataset_path,
        series_len=44,
    )

    # ---------------------------------------------------------
    # Use a subset for this smoke test.
    #
    # We do not need all 5392 samples just to verify that
    # initialization is wired correctly.
    # ---------------------------------------------------------

    X_test = X[:512]

    n_clusters = 4
    latent_dim = 10

    # ---------------------------------------------------------
    # Build autoencoder / encoder
    # ---------------------------------------------------------

    autoencoder, encoder, _ = build_lstm_autoencoder(
        series_len=44,
        latent_dim=latent_dim,
    )

    # Build the networks once.
    _ = autoencoder(X_test[:2], training=False)

    # ---------------------------------------------------------
    # Build joint DEESID model
    # ---------------------------------------------------------

    deesid_model = build_deesid_model(
        autoencoder=autoencoder,
        encoder=encoder,
        n_clusters=n_clusters,
        alpha=1.0,
        dist_metric="eucl",
    )

    # Build clustering layer weights.
    _ = deesid_model(X_test[:2], training=False)

    # ---------------------------------------------------------
    # K-Means initialization
    # ---------------------------------------------------------

    cluster_centers, cluster_labels, kmeans = initialize_deesid(
        model=deesid_model,
        encoder=encoder,
        X_train=X_test,
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
    )

    # ---------------------------------------------------------
    # Inspect latent representation
    # ---------------------------------------------------------

    Z = encoder(
        X_test,
        training=False,
    ).numpy()

    # ---------------------------------------------------------
    # Retrieve centers from the actual model
    # ---------------------------------------------------------

    model_centers = (
        deesid_model
        .get_layer("TSClustering")
        .get_weights()[0]
    )

    print("\n===== Pharmacy Initialization Test =====")

    print(f"Dataset shape:       {X.shape}")
    print(f"Test subset shape:   {X_test.shape}")
    print(f"Latent shape:        {Z.shape}")
    print(f"Cluster centers:     {cluster_centers.shape}")
    print(f"Initial labels:      {cluster_labels.shape}")
    print(f"Unique clusters:     {np.unique(cluster_labels)}")
    print(f"Cluster counts:      {np.bincount(cluster_labels)}")
    print(f"KMeans inertia:      {kmeans.inertia_:.6f}")
    print(f"Model center shape:  {model_centers.shape}")

    # ---------------------------------------------------------
    # Assertions
    # ---------------------------------------------------------

    assert X_test.shape == (512, 44, 1)

    assert Z.shape == (
        512,
        latent_dim,
    )

    assert cluster_centers.shape == (
        n_clusters,
        latent_dim,
    )

    assert cluster_labels.shape == (
        512,
    )

    assert len(np.unique(cluster_labels)) == n_clusters

    assert model_centers.shape == (
        n_clusters,
        latent_dim,
    )

    assert np.isfinite(Z).all()
    assert np.isfinite(cluster_centers).all()
    assert np.isfinite(model_centers).all()

    # Verify that the centers actually stored in the
    # TSClustering layer are exactly the K-Means centers.
    np.testing.assert_allclose(
        model_centers,
        cluster_centers,
        rtol=1e-6,
        atol=1e-6,
    )

    # ---------------------------------------------------------
    # Verify DEESID model outputs
    # ---------------------------------------------------------

    reconstruction, q = deesid_model(
        X_test[:8],
        training=False,
    )

    print(f"Reconstruction shape: {reconstruction.shape}")
    print(f"Q shape:              {q.shape}")
    print(f"Q row sums:           {q.numpy().sum(axis=1)}")

    assert reconstruction.shape == (
        8,
        44,
        1,
    )

    assert q.shape == (
        8,
        n_clusters,
    )

    np.testing.assert_allclose(
        q.numpy().sum(axis=1),
        np.ones(8),
        rtol=1e-5,
        atol=1e-5,
    )

    assert np.isfinite(q.numpy()).all()

    print("\nAll initialization checks passed.")