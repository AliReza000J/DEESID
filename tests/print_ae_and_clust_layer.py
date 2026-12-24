import numpy as np
import tensorflow as tf

from src.deesid.models import (
    build_lstm_autoencoder,
    TSClusteringLayer,
)

def print_nn_layers():
    autoencoder, encoder, _ = build_lstm_autoencoder(
        series_len=44,
        latent_dim=10,
    )

    print(autoencoder.summary())

    x = np.random.randn(8, 44, 1).astype(np.float32)

    z = encoder(x, training=False)
    reconstruction = autoencoder(x, training=False)

    print("Input:", x.shape)
    print("Latent:", z.shape)
    print("Reconstruction:", reconstruction.shape)


    clustering_layer = TSClusteringLayer(
        n_clusters=4,
        alpha=1.0,
        dist_metric="eucl",
        name="TSClustering",
    )

    q = clustering_layer(z)

    print("Q:", q.shape)
    print("Row sums:", tf.reduce_sum(q, axis=1).numpy())


    print(
        "Cluster centers:",
        clustering_layer.cluster_centers.shape,
    )