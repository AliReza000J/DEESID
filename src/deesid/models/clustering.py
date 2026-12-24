from __future__ import annotations

import tensorflow as tf
from tensorflow.keras import InputSpec
from tensorflow.keras.layers import Layer


class TSClusteringLayer(Layer):
    """
    DEC-style clustering layer used by the DEESID model.

    The layer maps latent representations to soft cluster assignments using
    Student's t-distribution.

    For the final DEESID configuration, Euclidean distance is used:

        d_ik = ||z_i - mu_k||_2

        q_ik = (1 + d_ik^2 / alpha)^(-(alpha + 1) / 2)

    followed by row-wise normalization.

    Parameters
    ----------
    n_clusters:
        Number of clusters.
    weights:
        Optional initial cluster-center weights.
        Expected shape: (n_clusters, latent_dim).
    alpha:
        Degrees-of-freedom parameter of the Student's t kernel.
    dist_metric:
        Distance metric. The final method uses ``"eucl"``.

    Input
    -----
    Tensor of shape:

        (batch, latent_dim)

    Output
    ------
    Tensor of shape:

        (batch, n_clusters)
    """

    def __init__(
        self,
        n_clusters: int,
        weights=None,
        alpha: float = 1.0,
        dist_metric: str = "eucl",
        **kwargs,
    ):
        super().__init__(**kwargs)

        if n_clusters <= 0:
            raise ValueError("n_clusters must be positive.")

        if alpha <= 0:
            raise ValueError("alpha must be positive.")

        if dist_metric != "eucl":
            raise ValueError(
                "The final DEESID implementation uses Euclidean distance. "
                f"Received dist_metric={dist_metric!r}."
            )

        self.n_clusters = int(n_clusters)
        self.alpha = float(alpha)
        self.dist_metric = dist_metric
        self.initial_weights = weights

        self.input_spec = InputSpec(ndim=2)

    def build(self, input_shape):
        if input_shape[-1] is None:
            raise ValueError(
                "The latent dimension must be known when building "
                "TSClusteringLayer."
            )

        latent_dim = int(input_shape[-1])

        self.cluster_centers = self.add_weight(
            shape=(self.n_clusters, latent_dim),
            initializer="glorot_uniform",
            name="cluster_centers",
            trainable=True,
        )

        if self.initial_weights is not None:
            initial_weights = tf.convert_to_tensor(
                self.initial_weights,
                dtype=self.cluster_centers.dtype,
            )

            expected_shape = (self.n_clusters, latent_dim)

            if tuple(initial_weights.shape) != expected_shape:
                raise ValueError(
                    "Invalid initial cluster-center shape: "
                    f"expected {expected_shape}, "
                    f"got {tuple(initial_weights.shape)}."
                )

            self.cluster_centers.assign(initial_weights)
            self.initial_weights = None

        super().build(input_shape)

    def call(self, inputs):
        """
        Compute soft cluster assignments.

        Parameters
        ----------
        inputs:
            Latent representations with shape
            (batch, latent_dim).

        Returns
        -------
        q:
            Soft assignments with shape
            (batch, n_clusters).
        """

        inputs = tf.convert_to_tensor(
            inputs,
            dtype=self.cluster_centers.dtype,
        )

        # (batch, 1, latent_dim)
        inputs_expanded = tf.expand_dims(
            inputs,
            axis=1,
        )

        # (1, n_clusters, latent_dim)
        centers_expanded = tf.expand_dims(
            self.cluster_centers,
            axis=0,
        )

        # Squared Euclidean distance:
        # (batch, n_clusters)
        squared_distance = tf.reduce_sum(
            tf.square(
                inputs_expanded - centers_expanded
            ),
            axis=-1,
        )

        # Student's t-distribution kernel.
        q = 1.0 / (
            1.0 + squared_distance / self.alpha
        )

        q = tf.pow(
            q,
            (self.alpha + 1.0) / 2.0,
        )

        # Row-wise normalization.
        q = q / tf.reduce_sum(
            q,
            axis=1,
            keepdims=True,
        )

        return q

    def get_config(self):
        config = super().get_config()

        config.update(
            {
                "n_clusters": self.n_clusters,
                "alpha": self.alpha,
                "dist_metric": self.dist_metric,
            }
        )

        return config