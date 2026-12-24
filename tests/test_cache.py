import numpy as np

from src.deesid.distances.cache import precompute_distances


def test_cache():
    X = np.random.randn(8, 44, 1).astype(np.float32)

    print("===== FIRST RUN =====")

    matrices_1 = precompute_distances(
        X,
        dataset_name="test_dataset",
        split="train",
        cache_dir="cache",
    )


    print("\n===== SECOND RUN =====")

    matrices_2 = precompute_distances(
        X,
        dataset_name="test_dataset",
        split="train",
        cache_dir="cache",
    )


    print("\n===== COMPARISON =====")

    for name in ["cid", "sbd", "euclidean"]:
        print(
            name,
            np.array_equal(
                matrices_1[name],
                matrices_2[name],
            ),
        )