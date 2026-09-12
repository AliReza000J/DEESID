from __future__ import annotations

import tensorflow as tf


def reconstruction_loss(
    y_true: tf.Tensor,
    y_pred: tf.Tensor,
) -> tf.Tensor:
    """
    Compute the mean squared reconstruction error.

    The ground-truth and reconstructed sequences are expected to have
    matching shapes. For the current univariate time-series model:

        y_true: (batch, series_len, 1)
        y_pred: (batch, series_len, 1)

    The loss is averaged over the batch, temporal, and feature dimensions.

    Parameters
    ----------
    y_true:
        Ground-truth input sequences.

    y_pred:
        Reconstructed sequences.

    Returns
    -------
    tf.Tensor
        Scalar mean squared reconstruction loss.
    """

    y_true = tf.convert_to_tensor(
        y_true,
        dtype=tf.float32,
    )
    y_pred = tf.convert_to_tensor(
        y_pred,
        dtype=tf.float32,
    )

    if y_true.shape.rank != y_pred.shape.rank:
        raise ValueError(
            "y_true and y_pred must have the same number of dimensions."
        )

    squared_error = tf.square(y_true - y_pred)

    return tf.reduce_mean(squared_error)