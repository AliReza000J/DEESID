import numpy as np
import tensorflow as tf

from src.dtc.models import build_lstm_autoencoder
from src.dtc.training import pretrain


np.random.seed(42)
tf.random.set_seed(42)

def run_pretrain_smoke():
    rng = np.random.default_rng(42)
    X = np.random.randn(16, 44, 1).astype(np.float32)

    base = rng.uniform(
            0.0,
            1.0,
            size=(16, 16),
    ).astype(np.float32)
    
    cid_matrix = (base + base.T) / 2.0
    sbd_matrix = (base + base.T) / 2.0
    
    np.fill_diagonal(cid_matrix, 0.0)
    np.fill_diagonal(sbd_matrix, 0.0)

    autoencoder, encoder, _ = build_lstm_autoencoder(
        series_len=44,
        latent_dim=10,
    )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=1e-3
    )

    history = {}

    pretrain(
        autoencoder=autoencoder,
        encoder=encoder,
        optimizer=optimizer,
        X_train=X,
        cid_matrix=cid_matrix,
        sbd_matrix=sbd_matrix,
        n_clusters=4,
        history=history,
        epochs=1,
        batch_size=8,
        patience=3,
        save_dir="results/test_pretrain",
    )

    assert len(history["pretrain_loss"]) == 1
    assert np.isfinite(history["pretrain_loss"][0])

    z = encoder(X, training=False)

    assert z.shape == (16, 10)