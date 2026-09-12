from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


DEFAULT_SERIES_LEN = 44


def load_dataset(
    path: str | Path,
    series_len: int = DEFAULT_SERIES_LEN,
    standardize: bool = True,
) -> np.ndarray:
    """
    Load a univariate customer time-series dataset from a CSV file.

    Each row represents one customer and contains `series_len`
    consecutive observations.

    Parameters
    ----------
    path:
        Path to the CSV dataset.
    series_len:
        Expected number of time steps per series.

    Returns
    -------
    np.ndarray
        Dataset with shape (n_samples, series_len, 1)
        and dtype float32.

    Raises
    ------
    FileNotFoundError
        If the dataset file does not exist.
    ValueError
        If the CSV cannot be converted to a valid numeric
        univariate time-series dataset.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"Dataset path is not a file: {path}"
        )

    if series_len <= 0:
        raise ValueError(
            f"series_len must be positive, got {series_len}."
        )

    # ---------------------------------------------------------
    # Load CSV
    # ---------------------------------------------------------
    dataframe = pd.read_csv(path)

    if dataframe.empty:
        raise ValueError(
            f"Dataset is empty: {path}"
        )

    # ---------------------------------------------------------
    # Convert all columns to numeric
    # ---------------------------------------------------------
    
    try:
        numeric_data = dataframe.apply(
            pd.to_numeric,
            errors="raise",
        )
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "Dataset contains non-numeric values. "
            "The loader expects a CSV containing only the "
            "time-series observations."
        ) from exc

    # ---------------------------------------------------------
    # Validate number of time steps
    # ---------------------------------------------------------

    if numeric_data.shape[1] != series_len:
        raise ValueError(
            f"Expected {series_len} time steps, "
            f"but found {numeric_data.shape[1]} columns "
            f"in {path}."
        )

    # ---------------------------------------------------------
    # Convert to NumPy
    # ---------------------------------------------------------

    X = numeric_data.to_numpy(
        dtype=np.float32,
        copy=True,
    )

    # ---------------------------------------------------------
    # Validate values
    # ---------------------------------------------------------

    if not np.isfinite(X).all():
        raise ValueError(
            "Dataset contains NaN or infinite values."
        )

    # ---------------------------------------------------------
    # Global standardization
    #
    # X_normalized =
    #     (X - X.mean()) / X.std()
    # ---------------------------------------------------------

    if standardize:
        mean = np.mean(X, dtype=np.float64)
        std = np.std(X, dtype=np.float64)

        if not np.isfinite(mean) or not np.isfinite(std):
            raise ValueError(
                "Dataset mean/std is not finite."
            )

        if std == 0.0:
            raise ValueError(
                "Cannot standardize a dataset with zero variance."
            )

        X = (
            (X.astype(np.float64) - mean) / std
        ).astype(np.float32)

    # ---------------------------------------------------------
    # Model input shape:
    #
    # (N, T) -> (N, T, 1)
    # ---------------------------------------------------------

    X = X[:, :, np.newaxis]

    return X