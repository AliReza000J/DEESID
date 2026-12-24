import numpy as np

from src.deesid.models import build_lstm_autoencoder


def test_lstm_autoencoder_shapes():
    series_len = 44
    latent_dim = 10
    batch_size = 8

    autoencoder, encoder, decoder = build_lstm_autoencoder(
        series_len=series_len,
        latent_dim=latent_dim,
    )

    x = np.random.randn(
        batch_size,
        series_len,
        1,
    ).astype(np.float32)

    z = encoder.predict(x, verbose=0)
    reconstruction = autoencoder.predict(x, verbose=0)
    decoded = decoder.predict(z, verbose=0)

    assert z.shape == (batch_size, latent_dim)
    assert reconstruction.shape == (batch_size, series_len, 1)
    assert decoded.shape == (batch_size, series_len, 1)