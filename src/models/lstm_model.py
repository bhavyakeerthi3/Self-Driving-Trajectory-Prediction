"""
lstm_model.py
-------------
Defines the LSTM-based trajectory prediction model using TensorFlow/Keras.

Architecture:
    Input  → LSTM(128, return_sequences=True) → Dropout(0.1)
           → LSTM(64) → Dropout(0.1)
           → Dense(32, relu) → Dense(output_dim)

Usage:
    from src.models.lstm_model import build_lstm_model
    model = build_lstm_model(seq_length=10, input_features=3, output_dim=3)
    model.summary()
"""

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input


def build_lstm_model(
    seq_length: int = 10,
    input_features: int = 3,
    output_dim: int = 3,
    lstm_units_1: int = 128,
    lstm_units_2: int = 64,
    dense_units: int = 32,
    dropout_rate: float = 0.1,
    l2_reg: float = 0.001,
    learning_rate: float = 0.001,
) -> tf.keras.Model:
    """
    Build and compile an LSTM model for trajectory prediction.

    Args:
        seq_length:      Number of past time steps in each input sequence.
        input_features:  Number of features per time step (e.g. 2 for x,y or 3 for x,y,z).
        output_dim:      Number of output values (predicted coordinates).
        lstm_units_1:    Units in the first LSTM layer.
        lstm_units_2:    Units in the second LSTM layer.
        dense_units:     Units in the intermediate Dense layer.
        dropout_rate:    Dropout rate between LSTM layers.
        l2_reg:          L2 regularisation coefficient on the first LSTM.
        learning_rate:   Adam learning rate.

    Returns:
        A compiled Keras Sequential model.
    """
    model = Sequential([
        Input(shape=(seq_length, input_features)),
        LSTM(
            lstm_units_1,
            return_sequences=True,
            kernel_regularizer=tf.keras.regularizers.L2(l2_reg),
        ),
        Dropout(dropout_rate),
        LSTM(lstm_units_2, return_sequences=False),
        Dropout(dropout_rate),
        Dense(dense_units, activation="relu"),
        Dense(output_dim),
    ])

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=learning_rate),
        loss="mse",
        metrics=["mae"],
    )
    return model


if __name__ == "__main__":
    model = build_lstm_model()
    model.summary()
