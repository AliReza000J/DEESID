from __future__ import annotations

import tensorflow as tf


def target_distribution(
    q: tf.Tensor,
    epsilon: float = 1e-8,
) -> tf.Tensor:
    """
    Compute the DEC target distribution.

    Given soft assignments q:

        p_ij = (q_ij^2 / sum_i q_ij)
               --------------------------------
               sum_j (q_ij^2 / sum_i q_ij)

    Parameters
    ----------
    q:
        Soft cluster assignments with shape (batch, n_clusters).

    epsilon:
        Numerical stability constant.

    Returns
    -------
    tf.Tensor
        DEC target distribution with the same shape as q.
    """

    q = tf.convert_to_tensor(
        q,
        dtype=tf.float32,
    )

    q = tf.clip_by_value(
        q,
        epsilon,
        1.0,
    )

    q = q / tf.reduce_sum(
        q,
        axis=1,
        keepdims=True,
    )

    weight = tf.square(q) / tf.reduce_sum(
        q,
        axis=0,
        keepdims=True,
    )

    p = weight / tf.reduce_sum(
        weight,
        axis=1,
        keepdims=True,
    )

    return p


def reliable_clustering_loss(
    p: tf.Tensor,
    q: tf.Tensor,
    reliable_mask: tf.Tensor,
) -> tf.Tensor:
    """
    Compute clustering cross-entropy only for reliable samples.

    Samples marked unreliable do not contribute to this loss.

    If no reliable samples exist, zero is returned.

    Parameters
    ----------
    p:
        DEC target distribution, shape (batch, n_clusters).

    q:
        Model soft assignments, shape (batch, n_clusters).

    reliable_mask:
        Boolean tensor of shape (batch,).

    Returns
    -------
    tf.Tensor
        Scalar clustering loss.
    """

    p = tf.convert_to_tensor(
        p,
        dtype=tf.float32,
    )

    q = tf.convert_to_tensor(
        q,
        dtype=tf.float32,
    )

    reliable_mask = tf.cast(
        reliable_mask,
        tf.bool,
    )

    per_sample_loss = tf.keras.losses.categorical_crossentropy(
        p,
        q,
    )

    reliable_losses = tf.boolean_mask(
        per_sample_loss,
        reliable_mask,
    )

    return tf.cond(
        tf.size(reliable_losses) > 0,
        lambda: tf.reduce_mean(reliable_losses),
        lambda: tf.constant(0.0, dtype=tf.float32),
    )