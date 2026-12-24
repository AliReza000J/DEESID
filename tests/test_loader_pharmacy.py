from pathlib import Path

import numpy as np

from src.deesid.data import load_dataset


def run_test_loader():
    dataset_path = Path("data/raw/pharmacyWeekly2.csv")

    X = load_dataset(
        dataset_path,
        series_len=44,
        standardize=True
    )

    print("\n===== Pharmacy Loader Test =====")

    print(f"Path:   {dataset_path}")
    print(f"Shape:  {X.shape}")
    print(f"Dtype:  {X.dtype}")
    print(f"Min:    {X.min():.6f}")
    print(f"Max:    {X.max():.6f}")
    print(f"Mean:   {X.mean():.6f}")
    print(f"Std:    {X.std():.6f}")

    # ---------------------------------------------------------
    # Assertions
    # ---------------------------------------------------------

    assert X.ndim == 3
    assert X.shape[1] == 44
    assert X.shape[2] == 1
    assert X.dtype == np.float32

    assert X.shape[0] > 0
    assert np.isfinite(X).all()

    print("\nAll loader checks passed.")