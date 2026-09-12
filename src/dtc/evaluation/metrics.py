from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    calinski_harabasz_score,
    fowlkes_mallows_score,
    normalized_mutual_info_score,
    precision_score,
    recall_score,
    silhouette_score,
)


# ---------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------


def _validate_labels(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate and normalize a pair of label arrays.
    """
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)

    if y_true.ndim != 1 or y_pred.ndim != 1:
        raise ValueError(
            "y_true and y_pred must be one-dimensional arrays."
        )

    if y_true.size != y_pred.size:
        raise ValueError(
            "y_true and y_pred must contain the same number "
            "of samples."
        )

    if y_true.size == 0:
        raise ValueError(
            "y_true and y_pred must not be empty."
        )

    return y_true, y_pred


def _build_contingency_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build a contingency matrix without assuming that labels are
    consecutive integers.

    Rows correspond to predicted clusters.
    Columns correspond to ground-truth classes.
    """
    y_true, y_pred = _validate_labels(
        y_true,
        y_pred,
    )

    true_labels = np.unique(y_true)
    pred_labels = np.unique(y_pred)

    true_to_index = {
        label: index
        for index, label in enumerate(true_labels)
    }

    pred_to_index = {
        label: index
        for index, label in enumerate(pred_labels)
    }

    contingency = np.zeros(
        (
            pred_labels.size,
            true_labels.size,
        ),
        dtype=np.int64,
    )

    for predicted_label, true_label in zip(
        y_pred,
        y_true,
    ):
        contingency[
            pred_to_index[predicted_label],
            true_to_index[true_label],
        ] += 1

    return (
        contingency,
        pred_labels,
        true_labels,
    )


def _hungarian_mapping(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute the optimal one-to-one mapping between predicted
    cluster labels and ground-truth labels using the Hungarian
    algorithm.

    Returns
    -------
    contingency:
        Predicted-cluster × true-class contingency matrix.

    pred_labels:
        Original predicted cluster labels corresponding to rows.

    true_labels:
        Original true labels corresponding to columns.
    """
    contingency, pred_labels, true_labels = (
        _build_contingency_matrix(
            y_true,
            y_pred,
        )
    )

    row_ind, col_ind = linear_sum_assignment(
        contingency.max() - contingency
    )

    return (
        contingency,
        pred_labels,
        true_labels,
    ), row_ind, col_ind


# ---------------------------------------------------------------------
# External clustering metrics
# ---------------------------------------------------------------------


def cluster_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Compute clustering accuracy using optimal Hungarian
    label matching.

    This metric is only defined when ground-truth labels
    are available.
    """
    (
        contingency,
        _,
        _,
    ), row_ind, col_ind = _hungarian_mapping(
        y_true,
        y_pred,
    )

    y_pred_size = np.asarray(y_pred).size

    return float(
        contingency[
            row_ind,
            col_ind,
        ].sum()
        / y_pred_size
    )


def cluster_purity(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> float:
    """
    Compute clustering purity.

    Each predicted cluster is assigned its majority
    ground-truth class.

    Unlike Hungarian accuracy, multiple predicted clusters
    may map to the same ground-truth class.
    """
    (
        contingency,
        _,
        _,
    ) = _build_contingency_matrix(
        y_true,
        y_pred,
    )

    correct = contingency.max(axis=1).sum()

    return float(
        correct / np.asarray(y_pred).size
    )


def cluster_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """
    Compute external clustering metrics.

    Accuracy, precision, and recall are computed after
    optimal Hungarian label matching.

    ARI and Fowlkes-Mallows are computed directly from
    the original cluster IDs because they are invariant
    to permutation of cluster labels.

    Returns
    -------
    dict[str, float]
        Accuracy, precision, recall, adjusted Rand index,
        and Fowlkes-Mallows index.
    """
    y_true, y_pred = _validate_labels(
        y_true,
        y_pred,
    )

    (
        contingency,
        pred_labels,
        true_labels,
    ), row_ind, col_ind = _hungarian_mapping(
        y_true,
        y_pred,
    )

    # ----------------------------------------------------------
    # Hungarian mapping
    # ----------------------------------------------------------

    label_mapping = {
        pred_labels[row]: true_labels[col]
        for row, col in zip(
            row_ind,
            col_ind,
        )
    }

    # Unmatched predicted clusters can occur when the number
    # of predicted clusters differs from the number of true
    # classes. Map them to their majority true class so that
    # precision/recall remain well-defined.
    for row, predicted_label in enumerate(pred_labels):
        if predicted_label not in label_mapping:
            label_mapping[predicted_label] = true_labels[
                int(np.argmax(contingency[row]))
            ]

    y_pred_mapped = np.asarray(
        [
            label_mapping[label]
            for label in y_pred
        ],
        dtype=np.int64,
    )

    # ----------------------------------------------------------
    # Metrics
    # ----------------------------------------------------------

    accuracy = float(
        contingency[
            row_ind,
            col_ind,
        ].sum()
        / y_pred.size
    )

    precision = precision_score(
        y_true,
        y_pred_mapped,
        average="weighted",
        zero_division=0,
    )

    recall = recall_score(
        y_true,
        y_pred_mapped,
        average="weighted",
        zero_division=0,
    )

    rand_index = adjusted_rand_score(
        y_true,
        y_pred,
    )

    fmi = fowlkes_mallows_score(
        y_true,
        y_pred,
    )

    return {
        "accuracy": accuracy,
        "precision": float(precision),
        "recall": float(recall),
        "rand_index": float(rand_index),
        "fowlkes_mallows_index": float(fmi),
    }


# ---------------------------------------------------------------------
# Internal clustering metrics
# ---------------------------------------------------------------------


def _validate_distance_matrix(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Validate a precomputed distance matrix and labels.
    """
    distance_matrix = np.asarray(
        distance_matrix,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if distance_matrix.ndim != 2:
        raise ValueError(
            "distance_matrix must be two-dimensional."
        )

    if (
        distance_matrix.shape[0]
        != distance_matrix.shape[1]
    ):
        raise ValueError(
            "distance_matrix must be square."
        )

    if distance_matrix.shape[0] != labels.size:
        raise ValueError(
            "Number of samples in distance_matrix "
            "must match labels."
        )

    return distance_matrix, labels


def _silhouette_is_defined(
    labels: np.ndarray,
) -> bool:
    """
    Check whether a silhouette score is mathematically
    defined for the given clustering.
    """
    n_samples = labels.size
    n_clusters = np.unique(labels).size

    return (
        n_clusters >= 2
        and n_clusters < n_samples
    )


def silhouette_precomputed(
    distance_matrix: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Compute silhouette score from a precomputed
    pairwise distance matrix.

    Returns -1.0 when the silhouette is undefined,
    preserving the original notebook convention.
    """
    distance_matrix, labels = _validate_distance_matrix(
        distance_matrix,
        labels,
    )
    
    distance_matrix = np.maximum(distance_matrix, 0.0)

    if not _silhouette_is_defined(labels):
        return -1.0

    return float(
        silhouette_score(
            distance_matrix,
            labels,
            metric="precomputed",
        )
    )


def silhouette_features(
    features: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Compute silhouette score directly in feature space
    using Euclidean distance.
    """
    features = np.asarray(
        features,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if features.ndim != 2:
        raise ValueError(
            "features must have shape "
            "(n_samples, n_features)."
        )

    if features.shape[0] != labels.size:
        raise ValueError(
            "Number of feature samples must match labels."
        )

    if not _silhouette_is_defined(labels):
        return -1.0

    return float(
        silhouette_score(
            features,
            labels,
        )
    )


def calinski_harabasz(
    features: np.ndarray,
    labels: np.ndarray,
) -> float:
    """
    Compute the Calinski-Harabasz score in feature space.

    Returns 0.0 when fewer than two clusters exist,
    preserving the original notebook convention.
    """
    features = np.asarray(
        features,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if features.ndim != 2:
        raise ValueError(
            "features must have shape "
            "(n_samples, n_features)."
        )

    if features.shape[0] != labels.size:
        raise ValueError(
            "Number of feature samples must match labels."
        )

    n_clusters = np.unique(labels).size

    if n_clusters < 2:
        return 0.0

    if n_clusters >= features.shape[0]:
        return 0.0

    return float(
        calinski_harabasz_score(
            features,
            labels,
        )
    )


# ---------------------------------------------------------------------
# Unified evaluation
# ---------------------------------------------------------------------


def evaluate_clustering(
    features: np.ndarray,
    labels: np.ndarray,
    cid_matrix: np.ndarray | None = None,
    sbd_matrix: np.ndarray | None = None,
    euclidean_matrix: np.ndarray | None = None,
    y_true: np.ndarray | None = None,
    method: str = "DTC",
    save: bool = False,
    save_path: Path | None = None
) -> dict[str, float | str]:
    """
    Evaluate a clustering solution.

    Internal metrics are always computed when their required
    inputs are available.

    External metrics are computed only when ground-truth
    labels are provided through ``y_true``.
    """
    features = np.asarray(
        features,
        dtype=np.float64,
    )

    labels = np.asarray(
        labels,
        dtype=np.int64,
    )

    if features.ndim != 2:
        raise ValueError(
            "features must have shape (n_samples, latent_dim)."
        )

    if features.shape[0] != labels.size:
        raise ValueError(
            "features and labels must contain the same "
            "number of samples."
        )

    if features.shape[0] == 0:
        raise ValueError(
            "features and labels must not be empty."
        )

    num_clusters = np.unique(labels).size

    # -----------------------------------------------------------------
    # Result schema
    # -----------------------------------------------------------------

    results: dict[str, float | str] = {
        "Method": method,

        # External metrics
        "ARI": np.nan,
        "NMI": np.nan,
        "Accuracy": np.nan,
        "Purity": np.nan,
        "Precision": np.nan,
        "Recall": np.nan,
        "F1_Mallows": np.nan,

        # Internal metrics
        "Sil_CID": -1.0,
        "Sil_SBD": -1.0,
        "Sil_EUCL": -1.0,
        "Sil_Feature": -1.0,
        "CH_Score": 0.0,
    }

    # -----------------------------------------------------------------
    # Internal metrics
    # -----------------------------------------------------------------
    
    if num_clusters > 1:

        if cid_matrix is not None:
            np.fill_diagonal(cid_matrix, 0)
            results["Sil_CID"] = silhouette_precomputed(
                cid_matrix,
                labels,
            )

        if sbd_matrix is not None:
            np.fill_diagonal(sbd_matrix, 0)
            results["Sil_SBD"] = silhouette_precomputed(
                sbd_matrix,
                labels,
            )

        if euclidean_matrix is not None:
            np.fill_diagonal(euclidean_matrix, 0)
            results["Sil_EUCL"] = silhouette_precomputed(
                euclidean_matrix,
                labels,
            )

        results["Sil_Feature"] = silhouette_features(
            features,
            labels,
        )

        results["CH_Score"] = calinski_harabasz(
            features,
            labels,
        )

    # -----------------------------------------------------------------
    # External metrics
    # -----------------------------------------------------------------

    if y_true is not None:

        y_true = np.asarray(
            y_true,
            dtype=np.int64,
        )

        if y_true.ndim != 1:
            raise ValueError(
                "y_true must be one-dimensional."
            )

        if y_true.size != labels.size:
            raise ValueError(
                "y_true and labels must contain the same "
                "number of samples."
            )

        external = cluster_metrics(
            y_true,
            labels,
        )

        results["ARI"] = float(
            external["rand_index"]
        )

        results["NMI"] = float(
            normalized_mutual_info_score(
                y_true,
                labels,
            )
        )

        results["Accuracy"] = float(
            external["accuracy"]
        )

        results["Purity"] = cluster_purity(
            y_true,
            labels,
        )

        results["Precision"] = float(
            external["precision"]
        )

        results["Recall"] = float(
            external["recall"]
        )

        results["F1_Mallows"] = float(
            external["fowlkes_mallows_index"]
        )

    # -----------------------------------------------------------------
    # Save Results to JSON
    # -----------------------------------------------------------------
    if save:
        if save_path is None:
            raise ValueError("save_path must be provided when save is True.")
        
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        clean_results = {
            k: (None if isinstance(v, float) and np.isnan(v) else v)
            for k, v in results.items()
        }
        
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(clean_results, f, indent=4, ensure_ascii=False)

    return results
