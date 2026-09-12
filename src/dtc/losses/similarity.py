from __future__ import annotations

import tensorflow as tf


def latent_similarity(z: tf.Tensor) -> tf.Tensor:
    """
    Compute pairwise cosine similarity between latent representations.

    Parameters
    ----------
    z : tf.Tensor
        Latent representations with shape (batch_size, latent_dim).

    Returns
    -------
    tf.Tensor
        Pairwise cosine-similarity matrix with shape
        (batch_size, batch_size).
    """
    z = tf.convert_to_tensor(z, dtype=tf.float32)

    z_normalized = tf.math.l2_normalize(z, axis=1)

    return tf.matmul(
        z_normalized,
        z_normalized,
        transpose_b=True,
    )


def distance_to_similarity(
    distance_matrix: tf.Tensor,
    sigma: float | tf.Tensor | None = None,
    epsilon: float = 1e-6,
) -> tf.Tensor:
    """
    Convert a distance matrix into a similarity matrix.

    The transformation follows the original notebook:

        S = exp(-D / sigma)

    If sigma is not provided, it is estimated as the mean
    of the distance matrix.

    Parameters
    ----------
    distance_matrix : tf.Tensor
        Pairwise distance matrix.

    sigma : float, tf.Tensor, or None, default=None
        Scaling parameter. If None, the mean distance is used.

    epsilon : float, default=1e-6
        Lower bound for sigma.

    Returns
    -------
    tf.Tensor
        Similarity matrix with the same shape as distance_matrix.
    """
    distance_matrix = tf.convert_to_tensor(
        distance_matrix,
        dtype=tf.float32,
    )

    # Match the notebook's numerical safeguard.
    distance_matrix = tf.maximum(distance_matrix, 0.0)

    if sigma is None:
        sigma = tf.reduce_mean(distance_matrix)

    sigma = tf.maximum(
        tf.cast(sigma, tf.float32),
        tf.cast(epsilon, tf.float32),
    )

    return tf.exp(-distance_matrix / sigma)


def smooth_l1(
    prediction: tf.Tensor,
    target: tf.Tensor,
) -> tf.Tensor:
    """
    Compute element-wise Smooth L1 loss.

    This is the unreduced form of the Smooth L1 expression used
    in the original notebook.

    Parameters
    ----------
    prediction : tf.Tensor
        Predicted similarity matrix.

    target : tf.Tensor
        Target similarity matrix.

    Returns
    -------
    tf.Tensor
        Element-wise Smooth L1 loss.
    """
    prediction = tf.convert_to_tensor(
        prediction,
        dtype=tf.float32,
    )

    target = tf.convert_to_tensor(
        target,
        dtype=tf.float32,
    )

    error = prediction - target
    abs_error = tf.abs(error)

    return tf.where(
        abs_error < 1.0,
        0.5 * tf.square(error),
        abs_error - 0.5,
    )


def similarity_preserving_loss(
    z: tf.Tensor,
    target_similarity: tf.Tensor,
) -> tf.Tensor:
    """
    Compute element-wise similarity-preserving Smooth L1 loss.

    Parameters
    ----------
    z : tf.Tensor
        Latent representations.

    target_similarity : tf.Tensor
        Target similarity matrix.

    Returns
    -------
    tf.Tensor
        Element-wise Smooth L1 loss between latent similarity
        and target similarity.
    """
    predicted_similarity = latent_similarity(z)

    target_similarity = tf.convert_to_tensor(
        target_similarity,
        dtype=tf.float32,
    )

    return smooth_l1(
        predicted_similarity,
        target_similarity,
    )