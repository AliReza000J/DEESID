import numpy as np
import tensorflow as tf

from src.deesid.losses import (
    reconstruction_loss,
    latent_similarity,
    distance_to_similarity,
    smooth_l1,
    target_distribution,
)


def test_losses():
    y_true = tf.random.normal((8, 44, 1))
    y_pred = tf.random.normal((8, 1, 44))

    loss = reconstruction_loss(y_true, y_pred)

    print(loss.shape)
    print(loss.numpy())


    z = tf.random.normal((8, 10))

    sim = latent_similarity(z)

    print(sim.shape)
    print(sim.numpy())

    d = tf.random.uniform((8, 8))

    s = distance_to_similarity(d)

    print(s.shape)
    print(s.numpy().min(), s.numpy().max())


    pred = tf.constant(
        [[0.0, 0.5, 2.0]],
        dtype=tf.float32,
    )

    target = tf.zeros_like(pred)

    print(
        smooth_l1(pred, target).numpy()
    )

    q = tf.constant(
        [
            [0.7, 0.2, 0.1, 0.0],
            [0.1, 0.6, 0.2, 0.1],
            [0.2, 0.1, 0.6, 0.1],
            [0.1, 0.1, 0.2, 0.6],
        ],
        dtype=tf.float32,
    )

    p = target_distribution(q)

    print(p.numpy())
    print(
        tf.reduce_sum(p, axis=1).numpy()
    )

    print("="*50)

    D = tf.constant([
        [0.0, 1.0, 2.0],
        [1.0, 0.0, 3.0],
        [2.0, 3.0, 0.0],
    ])

    S = distance_to_similarity(D)

    print(S.numpy())
    print("symmetric:", np.allclose(S.numpy(), S.numpy().T))
    print("diagonal:", np.diag(S.numpy()))

    prediction = tf.constant([[0.0, 0.5, 2.0]])
    target = tf.zeros_like(prediction)

    loss = smooth_l1(prediction, target)

    print("element-wise:", loss.numpy())
    print("mean:", tf.reduce_mean(loss).numpy())

    z = tf.constant([
        [1.0, 0.0],
        [0.0, 1.0],
        [1.0, 1.0],
    ])

    sim = latent_similarity(z)

    print(sim.numpy())