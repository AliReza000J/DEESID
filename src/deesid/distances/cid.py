from __future__ import annotations

import numpy as np


def complexity_estimate(series: np.ndarray, eps: float = 1e-9) -> float:
    """
    Compute the complexity estimate of a univariate time series.

    Parameters
    ----------
    series : np.ndarray
        One-dimensional time series.

    Returns
    -------
    float
        Complexity estimate based on first-order differences.
    """
    series = np.asarray(series, dtype=np.float64)

    if series.ndim != 1:
        raise ValueError(
            f"Expected a 1D time series, got shape {series.shape}."
        )

    return float(np.sqrt(np.sum(np.diff(series) ** 2) + eps))


def cid_distance(
    x: np.ndarray,
    y: np.ndarray,
) -> float:
    """
    Compute the Complexity-Invariant Distance (CID).

    This implementation reproduces the CID formulation used by the
    final DEESID implementation in the original notebook.

    Parameters
    ----------
    x, y : np.ndarray
        One-dimensional time series with the same length.

    Returns
    -------
    float
        CID distance.
    """
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)

    if x.ndim != 1 or y.ndim != 1:
        raise ValueError(
            f"CID expects 1D time series, got {x.shape} and {y.shape}."
        )

    if x.shape != y.shape:
        raise ValueError(
            f"Time series must have the same shape, got "
            f"{x.shape} and {y.shape}."
        )

    euclidean_dist = np.linalg.norm(x - y)

    complexity_x = complexity_estimate(x)
    complexity_y = complexity_estimate(y)

    if min(complexity_x, complexity_y) == 0.0:
        if complexity_x == complexity_y:
            complexity_ratio = 1.0
        else:
            complexity_ratio = np.inf
    else:
        complexity_ratio = (
            max(complexity_x, complexity_y)
            / min(complexity_x, complexity_y)
        )

    return float(euclidean_dist * complexity_ratio)


def cid_distance_matrix(data: np.ndarray) -> np.ndarray:
    """
    Compute a symmetric pairwise CID distance matrix.

    Parameters
    ----------
    data : np.ndarray
        Array of shape (n_series, series_length).

    Returns
    -------
    np.ndarray
        Symmetric distance matrix of shape (n_series, n_series).
    """
    data = np.asarray(data, dtype=np.float64)

    if data.ndim != 2:
        raise ValueError(
            f"Expected data with shape (n_series, series_length), "
            f"got {data.shape}."
        )

    n_series = data.shape[0]

    distance_matrix = np.zeros(
        (n_series, n_series),
        dtype=np.float64,
    )

    for i in range(n_series):
        for j in range(i, n_series):
            distance = cid_distance(data[i], data[j])
            distance_matrix[i, j] = distance
            distance_matrix[j, i] = distance

    return distance_matrix