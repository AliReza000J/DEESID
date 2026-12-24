# src/deesid/distances/sbd.py
from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np

_PROJECT_ROOT = Path(__file__).resolve().parents[3]

_SBD_PYTHON_EXEC = _PROJECT_ROOT / ".sbd_env" / "bin" / "python"
_WORKER_SCRIPT = Path(__file__).parent / "sbd_worker.py"


def sbd_distance_matrix(X: np.ndarray) -> np.ndarray:
    if not _SBD_PYTHON_EXEC.exists():
        raise FileNotFoundError(
            f"Isolated Python environment not found at {_SBD_PYTHON_EXEC}.\n"
            "Please run './setup_sbd_env.sh' in the project root to create it."
        )

    X = np.asarray(X)

    if X.ndim != 3:
        raise ValueError(f"Expected shape (n_samples, n_timesteps, n_channels), got {X.shape}.")

    if X.shape[2] != 1:
        raise ValueError(f"Expected 1 channel, got {X.shape[2]} channels.")

    with tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f_in, \
         tempfile.NamedTemporaryFile(suffix='.npy', delete=False) as f_out:
        input_file = f_in.name
        output_file = f_out.name

    try:
        X_to_save = np.swapaxes(X, 1, 2)
        np.save(input_file, X_to_save)

        cmd = [
            str(_SBD_PYTHON_EXEC),
            str(_WORKER_SCRIPT),
            "--input", input_file,
            "--output", output_file,
            "--project-root", str(_PROJECT_ROOT),
        ]

        env = os.environ.copy()
        env["PYTHONPATH"] = str(_PROJECT_ROOT)

        result = subprocess.run(cmd, env=env)
        # result = subprocess.run(cmd, capture_output=True, text=True, env=env)

        if result.returncode != 0:
            raise RuntimeError(f"SBD worker failed with return code {result.returncode}.")

        return np.load(output_file)

    finally:
        if os.path.exists(input_file):
            os.remove(input_file)
        if os.path.exists(output_file):
            os.remove(output_file)