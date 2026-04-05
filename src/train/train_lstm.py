"""
train_lstm.py
-------------
Training script for the LSTM trajectory prediction model.

Steps:
  1. Load preprocessed .npy data (X_train, y_train).
  2. Build the LSTM model defined in src/models/lstm_model.py.
  3. Train with EarlyStopping and ReduceLROnPlateau callbacks.
  4. Save the trained model and training history.

Usage:
    python src/train/train_lstm.py

Or with custom paths:
    python src/train/train_lstm.py --x_train X_train.npy --y_train y_train.npy \
                                   --output lstm_trajectory_model.keras
"""

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.models.lstm_model import build_lstm_model


def train(
    x_train_path: str,
    y_train_path: str,
    output_model_path: str,
    epochs: int = 50,
    batch_size: int = 32,
    validation_split: float = 0.2,
    history_csv: str = "training_history.csv",
):
    # ── Load data ────────────────────────────────────────────────────────────
    X_train = np.load(x_train_path)
    y_train = np.load(y_train_path, allow_pickle=True)

    if y_train.dtype == "object":
        y_train = np.array([np.array(item, dtype=np.float32) for item in y_train])

    print(f"✅ X_train shape: {X_train.shape}, dtype: {X_train.dtype}")
    print(f"✅ y_train shape: {y_train.shape}, dtype: {y_train.dtype}")

    seq_length    = X_train.shape[1]
    input_features = X_train.shape[2]
    output_dim    = y_train.shape[1]

    # ── Build model ───────────────────────────────────────────────────────────
    model = build_lstm_model(
        seq_length=seq_length,
        input_features=input_features,
        output_dim=output_dim,
    )
    model.summary()

    # ── Callbacks ─────────────────────────────────────────────────────────────
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=8, restore_best_weights=True
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=4, min_lr=1e-5
        ),
    ]

    # ── Train ─────────────────────────────────────────────────────────────────
    history = model.fit(
        X_train, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=validation_split,
        callbacks=callbacks,
    )

    # ── Save history ──────────────────────────────────────────────────────────
    pd.DataFrame(history.history).to_csv(history_csv, index=False)

    # ── Plot ──────────────────────────────────────────────────────────────────
    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(history.history["loss"], label="Train Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")
    plt.xlabel("Epochs"); plt.ylabel("Loss (MSE)")
    plt.legend(); plt.title("LSTM Training Loss Curve")

    plt.subplot(1, 2, 2)
    plt.plot(history.history["mae"], label="Train MAE")
    plt.plot(history.history["val_mae"], label="Validation MAE")
    plt.xlabel("Epochs"); plt.ylabel("Mean Absolute Error")
    plt.legend(); plt.title("LSTM Training MAE Curve")

    plt.tight_layout()
    plt.savefig("lstm_training_curves.png", dpi=150)
    plt.show()

    # ── Save model ────────────────────────────────────────────────────────────
    model.save(output_model_path)
    print(f"✅ Model training complete and saved as '{output_model_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train LSTM trajectory prediction model.")
    parser.add_argument("--x_train",  default="X_train.npy",                 help="Path to X_train.npy")
    parser.add_argument("--y_train",  default="y_train.npy",                 help="Path to y_train.npy")
    parser.add_argument("--output",   default="lstm_trajectory_model.keras",  help="Output model path")
    parser.add_argument("--epochs",   type=int, default=50)
    parser.add_argument("--batch_size", type=int, default=32)
    args = parser.parse_args()

    train(
        x_train_path=args.x_train,
        y_train_path=args.y_train,
        output_model_path=args.output,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )
