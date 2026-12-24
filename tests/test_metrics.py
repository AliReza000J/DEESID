import numpy as np

from src.deesid.evaluation.metrics import (
    cluster_metrics,
    cluster_accuracy,
    cluster_purity,
    silhouette_precomputed,
    silhouette_features,
    evaluate_clustering,
)

def test_metrics():
    y_true = np.array([0, 0, 1, 1, 2, 2])

    # Same clustering, but with permuted cluster IDs.
    y_pred = np.array([2, 2, 0, 0, 1, 1])

    print("cluster_metrics:")
    print(cluster_metrics(y_true, y_pred))

    print("accuracy:")
    print(cluster_accuracy(y_true, y_pred))

    print("purity:")
    print(cluster_purity(y_true, y_pred))

    features = np.array([
    [0.0, 0.0],
    [0.1, 0.0],
    [5.0, 5.0],
    [5.1, 5.0],
    [10.0, 10.0],
    [10.1, 10.0],
    ])

    from scipy.spatial.distance import cdist

    distance_matrix = cdist(
    features,
    features,
    metric="euclidean",
    )

    print("silhouette:")
    print(
    silhouette_precomputed(
        distance_matrix,
        y_pred,
        )
    )

    print("feature silhouette:")
    print(
    silhouette_features(
        features,
        y_pred,
        )
    )

    results = evaluate_clustering(
    features=features,
    labels=y_pred,
    euclidean_matrix=distance_matrix,
    y_true=y_true,
    )

    print("full evaluation:")
    for key, value in results.items():
        print(f"{key}: {value}")