from __future__ import annotations

import numpy as np


def compute_dynamic_thresholds(
    n_clusters: int,
    epoch: int,
    total_epochs: int,
) -> tuple[float, float]:
    """
    Compute the dynamic reliability thresholds used by DEESID.

    The original training procedure uses:

        kappa_t = K - (K - 1) * t / (T - 1)

        beta_1 = (kappa_t / K) / 2
        beta_2 = beta_1 / 2

    Parameters
    ----------
    n_clusters : int
        Number of clusters K.

    epoch : int
        Current zero-based epoch index.

    total_epochs : int
        Total number of training epochs T.

    Returns
    -------
    beta_1 : float
        Maximum-probability threshold.

    beta_2 : float
        Margin threshold.
    """
    if n_clusters < 2:
        raise ValueError(
            f"n_clusters must be >= 2, got {n_clusters}."
        )

    if total_epochs < 1:
        raise ValueError(
            f"total_epochs must be >= 1, got {total_epochs}."
        )

    if epoch < 0 or epoch >= total_epochs:
        raise ValueError(
            f"epoch must be in [0, {total_epochs - 1}], got {epoch}."
        )

    if total_epochs > 1:
        kappa = (
            n_clusters
            - (n_clusters - 1) * epoch / (total_epochs - 1)
        )
    else:
        kappa = float(n_clusters)

    beta_1 = (kappa / n_clusters) / 2.0
    beta_2 = beta_1 / 2.0

    return float(beta_1), float(beta_2)


def _confidence_and_margin(probabilities: np.ndarray):
    """
    Compute maximum probability and top-1/top-2 margin.

    Parameters
    ----------
    probabilities : np.ndarray
        Probability matrix of shape (n_samples, n_clusters).

    Returns
    -------
    max_probability : np.ndarray
        Maximum probability per sample.

    margin : np.ndarray
        Difference between the largest and second-largest
        probabilities per sample.
    """
    probabilities = np.asarray(probabilities, dtype=np.float32)

    if probabilities.ndim != 2:
        raise ValueError(
            "Expected a 2D probability matrix with shape "
            f"(n_samples, n_clusters), got {probabilities.shape}."
        )

    if probabilities.shape[1] < 2:
        raise ValueError(
            "At least two clusters are required to compute "
            "the top-1/top-2 margin."
        )

    sorted_probabilities = np.sort(
        probabilities,
        axis=1,
    )

    max_probability = sorted_probabilities[:, -1]

    margin = (
        sorted_probabilities[:, -1]
        - sorted_probabilities[:, -2]
    )

    return max_probability, margin


def compute_reliability_mask(
    q: np.ndarray,
    p: np.ndarray,
    beta_1: float,
    beta_2: float,
) -> np.ndarray:
    """
    Compute the reliable-sample mask.

    A sample is reliable according to q if:

        margin(q) >= beta_2
        OR
        max(q) >= beta_1

    Likewise for p.

    The final reliability criterion is:

        reliable = reliable_q OR reliable_p

    Parameters
    ----------
    q : np.ndarray
        Soft cluster assignments from the clustering layer.

    p : np.ndarray
        DEC target distribution.

    beta_1 : float
        Maximum-probability threshold.

    beta_2 : float
        Top-1/top-2 margin threshold.

    Returns
    -------
    np.ndarray
        Boolean reliability mask with shape (n_samples,).
    """
    q = np.asarray(q, dtype=np.float32)
    p = np.asarray(p, dtype=np.float32)

    if q.shape != p.shape:
        raise ValueError(
            f"q and p must have the same shape, got "
            f"{q.shape} and {p.shape}."
        )

    q_max, q_margin = _confidence_and_margin(q)
    p_max, p_margin = _confidence_and_margin(p)

    reliable_q = (
        (q_margin >= beta_2)
        | (q_max >= beta_1)
    )

    reliable_p = (
        (p_margin >= beta_2)
        | (p_max >= beta_1)
    )

    reliable_mask = reliable_q | reliable_p

    return reliable_mask


def reliable_indices(
    q: np.ndarray,
    p: np.ndarray,
    beta_1: float,
    beta_2: float,
) -> np.ndarray:
    """
    Return indices of reliable samples.
    """
    mask = compute_reliability_mask(
        q=q,
        p=p,
        beta_1=beta_1,
        beta_2=beta_2,
    )

    return np.flatnonzero(mask)