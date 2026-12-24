import numpy as np
import tensorflow as tf

from src.deesid.losses.reconstruction import reconstruction_loss


def test_reconstruction_loss():
    y_true = tf.zeros((8, 44, 1), dtype=tf.float32)
    y_pred = tf.ones((8, 44, 1), dtype=tf.float32)

    loss = reconstruction_loss(y_true, y_pred)

    assert loss.shape == ()
    np.testing.assert_allclose(
        loss.numpy(),
        1.0,
    )