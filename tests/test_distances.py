import numpy as np

from src.deesid.distances import (
    cid_distance_matrix,
    complexity_estimate,
    cid_distance,
    sbd_distance_matrix,
)

def test_dists():
    x = np.array([1.0, 2.0, 3.0, 4.0])

    print(complexity_estimate(x))

    x = np.array([1.0, 2.0, 3.0, 4.0])

    print(cid_distance(x, x))

    x = np.array([1.0, 2.0, 3.0, 4.0])
    y = np.array([2.0, 3.0, 4.0, 5.0])

    print(cid_distance(x, y))

    X = np.array([
        [1.0, 2.0, 3.0, 4.0],
        [2.0, 3.0, 4.0, 5.0],
        [4.0, 3.0, 2.0, 1.0],
    ])

    D = cid_distance_matrix(X)

    print(D)
    print("shape:", D.shape)
    print("symmetric:", np.allclose(D, D.T))
    print("diagonal:", np.diag(D))


    X = np.array([
        [[1.0], [2.0], [3.0], [4.0]],
        [[2.0], [3.0], [4.0], [5.0]],
        [[4.0], [3.0], [2.0], [1.0]],
    ], dtype=np.float32)

    D = sbd_distance_matrix(X)

    print("shape:", D.shape)
    print(D)
    print("dtype:", D.dtype)
    print("symmetric:", np.allclose(D, D.T))