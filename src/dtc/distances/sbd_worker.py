import sys
import os
import time
import argparse
import multiprocessing
from pathlib import Path

os.environ.pop("OMP_NUM_THREADS", None)
os.environ.pop("MKL_NUM_THREADS", None)
os.environ.pop("NUMEXPR_NUM_THREADS", None)
os.environ.pop("OPENBLAS_NUM_THREADS", None)

import numpy as np
from numba import set_num_threads

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--project-root", required=True)
    args = parser.parse_args()

    _MTSDISTEVAL_ROOT = Path(args.project_root) / "MTSDistEval"
    if str(_MTSDISTEVAL_ROOT) not in sys.path:
        sys.path.insert(0, str(_MTSDISTEVAL_ROOT))

    from MTSDistEval.src.distance_measures.sliding.sbd_numba_rocket_test import (
        SBD_Local_all_rocket,
    )


    print("Running SBD ...")
    print("="*70)

    print("[Worker] Loading data...")
    X = np.load(args.input)

    print(f"[Worker] Input shape: {X.shape}, dtype: {X.dtype}")

    max_cores = multiprocessing.cpu_count()
    set_num_threads(max_cores)
    print(f"[Worker] Numba set to use {max_cores} threads.")

    print("[Worker] Starting SBD calculation...")
    t0 = time.perf_counter()
    
    distance_matrix = SBD_Local_all_rocket(X, X)
    
    elapsed = time.perf_counter() - t0
    print(f"[Worker] SBD time: {elapsed:.2f} sec")
    print(f"[Worker] Output shape: {distance_matrix.shape}")

    np.save(args.output, np.asarray(distance_matrix))
    print("[Worker] Finished successfully.")

if __name__ == "__main__":
    main()
