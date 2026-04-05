"""
evaluate.py
-----------
Evaluation and visualisation script — compares LSTM vs Transformer predictions
on the same Argoverse test data.

Metrics computed:
  - MSE  (Mean Squared Error)
  - MAE  (Mean Absolute Error)
  - RMSE (Root Mean Squared Error)
  - ADE  (Average Displacement Error)  — average L2 distance across all steps
  - FDE  (Final Displacement Error)    — L2 distance at the final predicted position

Usage:
    python src/evaluate/evaluate.py \
        --data_path  /path/to/track_labels_amodal \
        --lstm_model lstm_trajectory_model.keras \
        --tf_model   trajectory_transformer.pth
"""

import argparse
import os
import json
import numpy as np
import torch
import torch.nn as nn
import tensorflow as tf
import matplotlib.pyplot as plt
from sklearn.metrics import mean_absolute_error, mean_squared_error

import sys
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.models.transformer_model import TrajectoryTransformer


# ── Data loader ───────────────────────────────────────────────────────────────

def load_argoverse_data(folder: str, past_frames: int = 10, future_frames: int = 1, max_samples: int = 100):
    """Load (input, target) pairs from Argoverse amodal tracking JSON files."""
    inputs, targets = [], []
    for file in os.listdir(folder):
        if file.endswith(".json"):
            with open(os.path.join(folder, file), "r") as f:
                data = json.load(f)
            frames = data.get("track_label_frames", [])
            if len(frames) >= past_frames + future_frames:
                traj = np.array(
                    [[fr["center"]["x"], fr["center"]["y"], fr["center"]["z"]] for fr in frames],
                    dtype=np.float32,
                )
                inputs.append(traj[:past_frames])
                targets.append(traj[past_frames])   # single next step, shape (3,)
        if len(inputs) >= max_samples:
            break
    return np.array(inputs, dtype=np.float32), np.array(targets, dtype=np.float32)


# ── Metrics ───────────────────────────────────────────────────────────────────

def compute_metrics(name: str, true: np.ndarray, pred: np.ndarray):
    """Print MSE / MAE / RMSE / ADE / FDE for a model."""
    mse  = mean_squared_error(true, pred)
    mae  = mean_absolute_error(true, pred)
    rmse = np.sqrt(mse)

    # ADE: mean L2 distance per sample (treating each row as a position)
    ade = np.mean(np.linalg.norm(true - pred, axis=1))
    # FDE: L2 distance at the final predicted coordinate (same as ADE for single-step)
    fde = np.mean(np.linalg.norm(true[:, :2] - pred[:, :2], axis=1))

    print(f"\n{'='*50}")
    print(f"  {name}")
    print(f"  MSE : {mse:.4f}")
    print(f"  MAE : {mae:.4f}")
    print(f"  RMSE: {rmse:.4f}")
    print(f"  ADE : {ade:.4f} m")
    print(f"  FDE : {fde:.4f} m")
    print(f"{'='*50}")

    return {"mse": mse, "mae": mae, "rmse": rmse, "ade": ade, "fde": fde}


# ── Visualisation ─────────────────────────────────────────────────────────────

def plot_comparison(true: np.ndarray, lstm_preds: np.ndarray, tf_preds: np.ndarray, n: int = 20):
    """Scatter plot comparing ground truth, LSTM, and Transformer predictions."""
    plt.figure(figsize=(10, 6))
    for i in range(min(n, len(true))):
        plt.plot(true[i][0], true[i][1], "go", label="Ground Truth" if i == 0 else "")
        plt.plot(lstm_preds[i][0], lstm_preds[i][1], "rx", label="LSTM" if i == 0 else "")
        plt.plot(tf_preds[i][0], tf_preds[i][1], "b+", label="Transformer" if i == 0 else "")

    plt.legend()
    plt.title("Trajectory Comparison: Ground Truth vs LSTM vs Transformer")
    plt.xlabel("X"); plt.ylabel("Y")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("trajectory_comparison.png", dpi=150)
    plt.show()
    print("✅ Comparison plot saved to 'trajectory_comparison.png'.")


def plot_metrics_bar(lstm_metrics: dict, tf_metrics: dict):
    """Side-by-side bar chart of evaluation metrics."""
    metric_names = ["MSE", "MAE", "RMSE", "ADE", "FDE"]
    lstm_vals = [lstm_metrics[k.lower()] for k in metric_names]
    tf_vals   = [tf_metrics[k.lower()]   for k in metric_names]

    x = np.arange(len(metric_names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, lstm_vals, width, label="LSTM",        color="#1f77b4")
    ax.bar(x + width / 2, tf_vals,   width, label="Transformer", color="#ff7f0e")

    ax.set_xticks(x)
    ax.set_xticklabels(metric_names)
    ax.set_ylabel("Score")
    ax.set_title("Model Evaluation Metrics Comparison")
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig("metrics_comparison.png", dpi=150)
    plt.show()
    print("✅ Metrics bar chart saved to 'metrics_comparison.png'.")


# ── Main ──────────────────────────────────────────────────────────────────────

def evaluate(
    data_path: str,
    lstm_model_path: str,
    transformer_model_path: str,
    max_samples: int = 100,
):
    # Load test data
    X, y = load_argoverse_data(data_path, max_samples=max_samples)
    print(f"✅ Loaded {len(X)} test samples.")

    # LSTM predictions (TensorFlow)
    lstm_model = tf.keras.models.load_model(lstm_model_path)
    lstm_preds = lstm_model.predict(X)

    # Transformer predictions (PyTorch)
    transformer_model = TrajectoryTransformer()
    transformer_model.load_state_dict(torch.load(transformer_model_path, map_location="cpu"))
    transformer_model.eval()

    with torch.no_grad():
        X_tensor = torch.tensor(X, dtype=torch.float32)
        tf_preds = transformer_model(X_tensor).numpy()

    # Compute metrics
    lstm_metrics = compute_metrics("LSTM", y, lstm_preds)
    tf_metrics   = compute_metrics("Transformer", y, tf_preds)

    # Visualise
    plot_comparison(y, lstm_preds, tf_preds)
    plot_metrics_bar(lstm_metrics, tf_metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate LSTM vs Transformer trajectory prediction models.")
    parser.add_argument("--data_path",    required=True,                          help="Path to Argoverse track_labels_amodal folder.")
    parser.add_argument("--lstm_model",   default="lstm_trajectory_model.keras",  help="Path to trained LSTM model.")
    parser.add_argument("--tf_model",     default="trajectory_transformer.pth",   help="Path to trained Transformer weights.")
    parser.add_argument("--max_samples",  type=int, default=100)
    args = parser.parse_args()

    evaluate(
        data_path=args.data_path,
        lstm_model_path=args.lstm_model,
        transformer_model_path=args.tf_model,
        max_samples=args.max_samples,
    )
