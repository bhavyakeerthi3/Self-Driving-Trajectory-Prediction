"""
generate_sequences.py
---------------------
Generates input/output sequence pairs from cleaned trajectory data
for use in LSTM and Transformer model training.

Usage:
    from src.data.generate_sequences import generate_sequences, generate_and_save_sequences
"""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


def generate_sequences(df: pd.DataFrame, seq_length: int = 20):
    """
    Generate (X, Y) sequence pairs from cleaned trajectory DataFrame.

    For each tracked object, creates overlapping windows of past positions
    (seq_length steps) and the next position as the target label.

    Args:
        df:         Cleaned trajectory DataFrame with columns TRACK_ID, TIMESTAMP, X, Y.
        seq_length: Number of past time steps per input sequence.

    Returns:
        X: numpy array of shape (N, seq_length, 2) — input sequences.
        Y: numpy array of shape (N, 2)             — target positions.
    """
    X, Y = [], []

    grouped = df.groupby("TRACK_ID")
    for _, group in grouped:
        group = group.sort_values(by="TIMESTAMP")
        positions = group[["X", "Y"]].values

        for i in range(len(positions) - seq_length):
            X.append(positions[i : i + seq_length])
            Y.append(positions[i + seq_length])

    return np.array(X), np.array(Y)


def generate_sequences_3d(df: pd.DataFrame, seq_length: int = 10):
    """
    Generate (X, Y) sequence pairs from 3D tracking data (x, y, z).

    Args:
        df:         Tracking DataFrame with columns track_id, timestamp, x, y, z.
        seq_length: Number of past time steps per input sequence.

    Returns:
        X: numpy array of shape (N, seq_length, 3).
        Y: numpy array of shape (N, 3).
    """
    X, Y = [], []

    for track_id in df["track_id"].unique():
        object_data = (
            df[df["track_id"] == track_id]
            .sort_values("timestamp")
        )
        for i in range(len(object_data) - seq_length):
            seq = object_data.iloc[i : i + seq_length][["x", "y", "z"]].values
            label = object_data.iloc[i + seq_length][["x", "y", "z"]].values
            X.append(seq)
            Y.append(label)

    return np.array(X), np.array(Y)


def generate_and_save_sequences(
    df: pd.DataFrame,
    output_path: str,
    seq_length: int = 20,
    test_size: float = 0.2,
    random_state: int = 42,
):
    """
    Generate sequences from a DataFrame and save to a .npz file.

    Args:
        df:           Cleaned trajectory DataFrame.
        output_path:  Where to save the .npz file (e.g. 'trajectory_sequences.npz').
        seq_length:   Length of each input sequence.
        test_size:    Fraction of data reserved for testing.
        random_state: Seed for reproducibility.
    """
    X, Y = generate_sequences(df, seq_length=seq_length)
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=test_size, random_state=random_state
    )
    np.savez(output_path, X_train=X_train, Y_train=Y_train, X_test=X_test, Y_test=Y_test)
    print(f"✅ Sequence generation complete. Data saved as '{output_path}'.")
    print(f"   Train samples: {len(X_train)}  |  Test samples: {len(X_test)}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 3:
        print("Usage: python generate_sequences.py <cleaned_csv_path> <output_npz_path>")
        sys.exit(1)

    csv_path = sys.argv[1]
    out_path = sys.argv[2]

    df = pd.read_csv(csv_path)
    generate_and_save_sequences(df, output_path=out_path)
