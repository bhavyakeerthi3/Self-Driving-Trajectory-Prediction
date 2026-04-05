"""
load_tracking_data.py
---------------------
Loads Argoverse v1 3D Tracking dataset from JSON files.
Each JSON file contains trajectory frames for a single tracked object.

Usage:
    from src.data.load_tracking_data import load_json_data
    df = load_json_data("/path/to/track_labels_amodal")
"""

import os
import json
import pandas as pd


def load_json_data(json_dir: str) -> pd.DataFrame:
    """
    Load all JSON tracking label files from a directory and return
    a unified DataFrame with columns: track_id, timestamp, x, y, z.

    Args:
        json_dir: Path to the folder containing .json tracking label files.

    Returns:
        A sorted pandas DataFrame with trajectory data.
    """
    all_data = []

    for filename in os.listdir(json_dir):
        if filename.endswith(".json"):
            filepath = os.path.join(json_dir, filename)
            with open(filepath, "r") as f:
                data = json.load(f)

            object_id = data["uuid"]
            frames = data["track_label_frames"]

            for frame in frames:
                entry = {
                    "track_id": object_id,
                    "timestamp": frame["timestamp"],
                    "x": frame["center"]["x"],
                    "y": frame["center"]["y"],
                    "z": frame["center"]["z"],
                }
                all_data.append(entry)

    df = pd.DataFrame(all_data)
    df = df.sort_values(by=["track_id", "timestamp"]).reset_index(drop=True)
    return df


if __name__ == "__main__":
    import sys
    if len(sys.argv) < 2:
        print("Usage: python load_tracking_data.py <path_to_json_dir>")
        sys.exit(1)

    json_dir = sys.argv[1]
    df = load_json_data(json_dir)
    print(df.head())
    print(f"\nLoaded {len(df)} trajectory points across {df['track_id'].nunique()} tracks.")
