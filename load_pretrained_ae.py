from pathlib import Path

from src.dtc.data import load_dataset
from src.dtc.distances.cache import precompute_distances
from src.dtc.models import build_lstm_autoencoder
from src.dtc.training.initialization import (
    build_dtc_model,
    initialize_dtc,
)
from src.dtc.training.pretrain import pretrain
from src.dtc.training.trainer import train


# ============================================================
# Configuration
# ============================================================

DATASET_PATH = Path("data/raw/pharmacyWeekly2.csv")

RESULT_DIR = Path("results/smoke_pharmacy")

SERIES_LEN = 44

autoencoder, encoder, decoder = build_lstm_autoencoder(
    series_len=SERIES_LEN,
    latent_dim=10,
)

encoder.load_weights("./ae_epoch_30.h5", by_name=True)
decoder.load_weights("./ae_epoch_30.h5", by_name=True)


X_train = load_dataset(
        DATASET_PATH,
        series_len=SERIES_LEN,
        standardize=True
    )

z = encoder.predict(X_train, verbose=0)

print(z.shape)
print(z.mean())
print(z.std())