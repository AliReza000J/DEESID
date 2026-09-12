from __future__ import annotations

from tensorflow.keras import Model
from tensorflow.keras.layers import (
    Attention,
    Concatenate,
    Dense,
    Input,
    LSTM,
    RepeatVector,
    TimeDistributed,
)


def build_lstm_autoencoder(
    series_len: int = 44,
    latent_dim: int = 10,
) -> tuple[Model, Model, Model]:
    """
    Build an LSTM sequence autoencoder for univariate time series.

    The encoder maps an input sequence to a fixed-dimensional latent
    representation, while the decoder reconstructs a sequence with the
    same temporal length and feature dimension as the input.

    Parameters
    ----------
    series_len:
        Length of each univariate time series.
    latent_dim:
        Dimension of the latent representation.

    Returns
    -------
    autoencoder:
        Full autoencoder mapping input sequences to reconstructions.

    encoder:
        Encoder mapping input sequences to latent representations.

    decoder:
        Decoder mapping latent representations back to reconstructed
        sequences.

    Notes
    -----
    Expected input shape:
        (batch, series_len, 1)

    Expected latent shape:
        (batch, latent_dim)

    Expected reconstruction shape:
        (batch, series_len, 1)

    The reconstruction is intentionally sequence-to-sequence: the decoder
    produces one scalar value for each temporal position.
    """

    if series_len <= 0:
        raise ValueError("series_len must be positive.")

    if latent_dim <= 0:
        raise ValueError("latent_dim must be positive.")

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------
    encoder_input = Input(
        shape=(series_len, 1),
        name="input",
    )

    encoded = LSTM(
        256,
        return_sequences=True,
        name="encoded_lstm1",
    )(encoder_input)

    encoded = LSTM(
        128,
        return_sequences=True,
        name="encoded_lstm2",
    )(encoded)

    # Self-attention over the temporal representation.
    attention = Attention(
        name="encoded_atten",
    )([encoded, encoded, encoded])

    # Preserve both the original temporal representation and
    # the attention-enhanced representation.
    merged = Concatenate(
        axis=-1,
        name="encoded_concat",
    )([encoded, attention])

    encoded = LSTM(
        64,
        name="encoded_lstm3",
    )(merged)

    latent = Dense(
        latent_dim,
        name="final_latent",
    )(encoded)

    encoder = Model(
        inputs=encoder_input,
        outputs=latent,
        name="encoder",
    )

    # ------------------------------------------------------------------
    # Decoder
    # ------------------------------------------------------------------
    decoder_input = Input(
        shape=(latent_dim,),
        name="decoder_input",
    )

    # Expand the latent representation across the complete temporal
    # dimension so that the decoder can reconstruct all time steps.
    decoded = RepeatVector(
        series_len,
        name="decoder_repeat",
    )(decoder_input)

    decoded = LSTM(
        64,
        return_sequences=True,
        name="decoded_lstm1",
    )(decoded)

    decoded = LSTM(
        128,
        return_sequences=True,
        name="decoded_lstm2",
    )(decoded)

    decoded = LSTM(
        256,
        return_sequences=True,
        name="decoded_lstm3",
    )(decoded)

    # Self-attention over the reconstructed temporal representation.
    attention = Attention(
        name="decoded_atten",
    )([decoded, decoded, decoded])

    decoded = Concatenate(
        axis=-1,
        name="decoded_concat",
    )([decoded, attention])

    # One scalar output for each temporal position.
    decoder_output = TimeDistributed(
        Dense(1),
        name="decoded_timeD",
    )(decoded)

    decoder = Model(
        inputs=decoder_input,
        outputs=decoder_output,
        name="decoder",
    )

    # ------------------------------------------------------------------
    # Full autoencoder
    # ------------------------------------------------------------------
    reconstructed = decoder(
        encoder(encoder_input)
    )

    autoencoder = Model(
        inputs=encoder_input,
        outputs=reconstructed,
        name="AE",
    )

    return autoencoder, encoder, decoder