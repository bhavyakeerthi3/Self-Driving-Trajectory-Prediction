"""
preprocess.py
-------------
Preprocessing pipeline for Argoverse trajectory data.

Steps:
  1. Merge multiple CSV files from the forecasting dataset into one DataFrame.
  2. Handle missing values via linear interpolation.
  3. Normalize timestamps to seconds.
  4. Normalize X, Y coordinates using MinMaxScaler.
  5. Sort by TRACK_ID and TIMESTAMP.

Usage:
    from src.data.preprocess import load_and_preprocess_forecasting_csvs
    df, scaler = load_and_preprocess_forecasting_csvs("/path/to/csv_folder")
"""

import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler


def load_and_preprocess_forecasting_csvs(data_folder: str):
    """
    Load and preprocess all CSV files from the Argoverse motion forecasting dataset.

    Args:
        data_folder: Path to the folder containing .csv trajectory files.

    Returns:
        df:     Cleaned and normalized DataFrame.
        scaler: Fitted MinMaxScaler for inverse-transforming predictions.
    """
    # Load all CSV files
    all_files = [
        os.path.join(data_folder, f)
        for f in os.listdir(data_folder)
        if f.endswith(".csv")
    ]
    if not all_files:
        raise FileNotFoundError(f"No CSV files found in: {data_folder}")

    df_list = [pd.read_csv(f) for f in all_files]
    df = pd.concat(df_list, ignore_index=True)

    # Handle missing values
    df = df.infer_objects(copy=False)
    df.interpolate(method="linear", inplace=True)

    # Normalize TIMESTAMP to seconds (relative to first entry)
    df["TIMESTAMP"] = df["TIMESTAMP"] - df["TIMESTAMP"].min()
    df["TIMESTAMP"] = df["TIMESTAMP"] / 1e6  # nanoseconds → seconds

    # Normalize X, Y
    scaler = MinMaxScaler()
    df[["X", "Y"]] = scaler.fit_transform(df[["X", "Y"]])

    # Sort
    df = df.sort_values(by=["TRACK_ID", "TIMESTAMP"])

    return df, scaler


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python preprocess.py <path_to_csv_folder>")
        sys.exit(1)

    folder = sys.argv[1]
    df, scaler = load_and_preprocess_forecasting_csvs(folder)
    output_path = os.path.join(folder, "cleaned_trajectory_data.csv")
    df.to_csv(output_path, index=False)
    print(f"✅ Data preprocessing complete. File saved as '{output_path}'.")
    print(df.head())
