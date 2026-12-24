from pathlib import Path

import numpy as np

from src.deesid.data import load_dataset
from src.deesid.distances.cache import precompute_distances
from src.deesid.models import build_lstm_autoencoder
from src.deesid.training.initialization import (
    build_deesid_model,
    initialize_deesid,
)
from src.deesid.training.pretrain import pretrain
from src.deesid.training.trainer import train


# ============================================================
# Configuration
# ============================================================

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")

RESULT_DIR = Path("results/pharmacy")

SERIES_LEN = 44

autoencoder, encoder, decoder = build_lstm_autoencoder(
    series_len=SERIES_LEN,
    latent_dim=10,
)

encoder.load_weights(RESULT_DIR / "pretrain/ae_epoch_30.h5", by_name=True)
decoder.load_weights(RESULT_DIR / "pretrain/ae_epoch_30.h5", by_name=True)


X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=True
    )

z = encoder.predict(X_train, verbose=0)

print(z.shape)
print(z.mean())
print(z.std())

np.save(RESULT_DIR / "features_pretrained.npy", z)