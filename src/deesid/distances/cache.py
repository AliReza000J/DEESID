from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time

import numpy as np

from src.deesid.distances.cid import cid_distance_matrix
from src.deesid.distances.sbd import sbd_distance_matrix


CACHE_VERSION = "1"


def _validate_input(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=np.float32)

    if X.ndim != 3:
        raise ValueError(
            "Expected X with shape "
            f"(n_samples, n_timesteps, n_channels), got {X.shape}."
        )

    if X.shape[2] != 1:
        raise ValueError(
            "The current DEESID pipeline expects univariate time series "
            f"with one channel, got {X.shape[2]} channels."
        )

    return X


def _data_fingerprint(X: np.ndarray) -> str:
    """
    Create a deterministic fingerprint for the input array.
    """
    X = np.ascontiguousarray(X)

    hasher = hashlib.sha256()
    hasher.update(str(X.shape).encode("utf-8"))
    hasher.update(str(X.dtype).encode("utf-8"))
    hasher.update(X.tobytes())

    return hasher.hexdigest()


def _metadata_path(cache_path: Path) -> Path:
    return cache_path / "metadata.json"


def _save_metadata(
    cache_path: Path,
    X: np.ndarray,
    fingerprint: str,
) -> None:
    metadata = {
        "cache_version": CACHE_VERSION,
        "shape": list(X.shape),
        "dtype": str(X.dtype),
        "fingerprint": fingerprint,
        "matrices": [
            "cid",
            "sbd",
            "euclidean",
        ],
    }

    with _metadata_path(cache_path).open("w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)


def _load_metadata(cache_path: Path) -> dict:
    metadata_path = _metadata_path(cache_path)

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Cache metadata not found: {metadata_path}"
        )

    with metadata_path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _cache_is_valid(
    cache_path: Path,
    X: np.ndarray,
) -> bool:
    required_files = [
        cache_path / "cid.npy",
        cache_path / "sbd.npy",
        cache_path / "euclidean.npy",
        cache_path / "metadata.json",
    ]

    if not all(path.exists() for path in required_files):
        return False

    try:
        metadata = _load_metadata(cache_path)
    except (OSError, json.JSONDecodeError):
        return False

    current_fingerprint = _data_fingerprint(X)

    return (
        metadata.get("cache_version") == CACHE_VERSION
        and metadata.get("shape") == list(X.shape)
        and metadata.get("dtype") == str(X.dtype)
        and metadata.get("fingerprint") == current_fingerprint
        and metadata.get("matrices")
        == ["cid", "sbd", "euclidean"]
    )


def _load_matrices(cache_path: Path) -> dict[str, np.ndarray]:
    return {
        "cid": np.load(cache_path / "cid.npy"),
        "sbd": np.load(cache_path / "sbd.npy"),
        "euclidean": np.load(cache_path / "euclidean.npy"),
    }


def _euclidean_distance_matrix(X: np.ndarray) -> np.ndarray:
    """
    Compute the pairwise Euclidean distance matrix without creating
    an intermediate array of shape (N, N, T).

    Uses:

        ||x_i - x_j||^2
        = ||x_i||^2 + ||x_j||^2 - 2 x_i^T x_j
    """
    X_flat = X.reshape(X.shape[0], -1).astype(
        np.float64,
        copy=False,
    )

    squared_norms = np.sum(
        X_flat * X_flat,
        axis=1,
        keepdims=True,
    )

    squared_distances = (
        squared_norms
        + squared_norms.T
        - 2.0 * (X_flat @ X_flat.T)
    )

    # Floating-point round-off can produce tiny negative values.
    squared_distances = np.maximum(
        squared_distances,
        0.0,
    )

    return np.sqrt(squared_distances)


def precompute_distances(
    X: np.ndarray,
    dataset_name: str,
    split: str = "train",
    cache_dir: str | Path = "cache",
    force: bool = False,
) -> dict[str, np.ndarray]:
    """
    Precompute and cache pairwise distance matrices.

    Parameters
    ----------
    X:
        Input time series with shape
        (n_samples, n_timesteps, 1).

    dataset_name:
        Dataset identifier, e.g. "pharmacy".

    split:
        Dataset split identifier, e.g. "train".

    cache_dir:
        Root directory for cached matrices.

    force:
        If True, recompute matrices even when a valid cache exists.

    Returns
    -------
    dict[str, np.ndarray]
        Dictionary containing:

        - "cid"
        - "sbd"
        - "euclidean"
    """
    X = _validate_input(X)

    cache_path = (
        Path(cache_dir)
        / dataset_name
        / split
    )
    cache_path.mkdir(parents=True, exist_ok=True)

    if not force and _cache_is_valid(cache_path, X):
        print(f"Loading cached distance matrices: {cache_path}")
        return _load_matrices(cache_path)

    print(f"Computing distance matrices: {cache_path}")
    total_start = time.perf_counter()

    # ------------------------------------------------------------------
    # CID
    # ------------------------------------------------------------------
    start = time.perf_counter()
    X_cid = X[:, :, 0]
    cid_matrix = cid_distance_matrix(X_cid)
    print(f"  CID: {time.perf_counter() - start:.2f}s")

    # ------------------------------------------------------------------
    # SBD
    # ------------------------------------------------------------------
    start = time.perf_counter()
    sbd_matrix = sbd_distance_matrix(X)
    print(f"  SBD: {time.perf_counter() - start:.2f}s")

    # ------------------------------------------------------------------
    # Euclidean
    # ------------------------------------------------------------------
    start = time.perf_counter()
    euclidean_matrix = _euclidean_distance_matrix(X)
    print(f"  EUCL: {time.perf_counter() - start:.2f}s")

    print(f"  Total:      {time.perf_counter() - total_start:.2f} s")

    cid_matrix = np.asarray(cid_matrix)
    sbd_matrix = np.asarray(sbd_matrix)
    euclidean_matrix = np.asarray(euclidean_matrix)

    # ------------------------------------------------------------------
    # Basic validation
    # ------------------------------------------------------------------
    n_samples = X.shape[0]
    expected_shape = (n_samples, n_samples)

    for name, matrix in {
        "cid": cid_matrix,
        "sbd": sbd_matrix,
        "euclidean": euclidean_matrix,
    }.items():
        if matrix.shape != expected_shape:
            raise ValueError(
                f"{name.upper()} matrix has shape {matrix.shape}, "
                f"expected {expected_shape}."
            )

    # ------------------------------------------------------------------
    # Save
    # ------------------------------------------------------------------
    np.save(cache_path / "cid.npy", cid_matrix)
    np.save(cache_path / "sbd.npy", sbd_matrix)
    np.save(cache_path / "euclidean.npy", euclidean_matrix)

    fingerprint = _data_fingerprint(X)

    _save_metadata(
        cache_path,
        X,
        fingerprint,
    )

    print("Distance matrices cached successfully.")

    return {
        "cid": cid_matrix,
        "sbd": sbd_matrix,
        "euclidean": euclidean_matrix,
    }