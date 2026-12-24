import numpy as np

from src.deesid.training import (
    compute_dynamic_thresholds,
    compute_reliability_mask,
    reliable_indices,
)

def test_reliability():
    K = 4
    T = 30

    beta_1_start, beta_2_start = compute_dynamic_thresholds(
        n_clusters=K,
        epoch=0,
        total_epochs=T,
    )

    beta_1_end, beta_2_end = compute_dynamic_thresholds(
        n_clusters=K,
        epoch=T - 1,
        total_epochs=T,
    )

    print("start:", beta_1_start, beta_2_start)
    print("end:", beta_1_end, beta_2_end)

    q = np.array([
        [0.90, 0.05, 0.03, 0.02],
        [0.40, 0.30, 0.20, 0.10],
        [0.26, 0.25, 0.24, 0.25],
        [0.55, 0.20, 0.15, 0.10],
    ], dtype=np.float32)

    p = np.array([
        [0.70, 0.10, 0.10, 0.10],
        [0.35, 0.35, 0.20, 0.10],
        [0.25, 0.25, 0.25, 0.25],
        [0.40, 0.30, 0.20, 0.10],
    ], dtype=np.float32)

    mask = compute_reliability_mask(
        q=q,
        p=p,
        beta_1=0.5,
        beta_2=0.25,
    )

    print("mask:", mask)
    print("indices:", reliable_indices(q, p, 0.5, 0.25))
    print("ratio:", mask.mean())


    q = np.array([
        [0.25, 0.25, 0.25, 0.25],
    ], dtype=np.float32)

    p = q.copy()

    mask = compute_reliability_mask(
        q,
        p,
        beta_1=0.5,
        beta_2=0.25,
    )

    print(mask)