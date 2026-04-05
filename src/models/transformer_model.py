"""
transformer_model.py
--------------------
Defines the Transformer-based trajectory prediction model using PyTorch.

Architecture:
    Input (x, y, z per time step)
      → Linear Embedding (input_dim → embed_dim)
      → nn.Transformer Encoder (num_layers encoder layers, num_heads attention heads)
      → Take final token output
      → Linear Output head (embed_dim → output_dim)

Usage:
    from src.models.transformer_model import TrajectoryTransformer
    model = TrajectoryTransformer()
    model.eval()
"""

import torch
import torch.nn as nn


class TrajectoryTransformer(nn.Module):
    """
    Transformer-based model for multi-step trajectory prediction.

    Args:
        input_dim:   Feature dimension per time step (default 3 for x, y, z).
        embed_dim:   Internal embedding dimension.
        num_heads:   Number of attention heads in the Transformer encoder.
        num_layers:  Number of Transformer encoder layers.
        output_dim:  Number of output coordinates to predict.
    """

    def __init__(
        self,
        input_dim: int = 3,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 3,
        output_dim: int = 3,
    ):
        super().__init__()
        self.embedding = nn.Linear(input_dim, embed_dim)
        self.transformer = nn.Transformer(
            d_model=embed_dim,
            nhead=num_heads,
            num_encoder_layers=num_layers,
            batch_first=True,
        )
        self.fc_out = nn.Linear(embed_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Tensor of shape (batch, seq_len, input_dim).

        Returns:
            Tensor of shape (batch, output_dim) — predicted next position.
        """
        x = self.embedding(x)           # (B, T, embed_dim)
        x = self.transformer(x, x)      # Encoder-decoder self-attention
        return self.fc_out(x[:, -1, :]) # Use the final time step token


class ArgoverseDataset(torch.utils.data.Dataset):
    """
    PyTorch Dataset that loads trajectory (past → future) pairs
    from Argoverse amodal tracking JSON files.

    Args:
        folder_path:    Path to folder containing .json track label files.
        past_frames:    Number of past frames used as the model input.
        future_frames:  Number of future frames to predict (only 1 used currently).
        max_samples:    Cap on total number of samples to load.
    """

    def __init__(
        self,
        folder_path: str,
        past_frames: int = 10,
        future_frames: int = 1,
        max_samples: int = 100,
    ):
        import os, json, numpy as np

        self.data = []
        for file in os.listdir(folder_path):
            if file.endswith(".json"):
                with open(os.path.join(folder_path, file), "r") as f:
                    json_data = json.load(f)
                    frames = json_data.get("track_label_frames", [])
                    if len(frames) >= past_frames + future_frames:
                        traj = np.array(
                            [[fr["center"]["x"], fr["center"]["y"], fr["center"]["z"]]
                             for fr in frames],
                            dtype=np.float32,
                        )
                        # Normalise per-trajectory
                        mean = traj.mean(axis=0)
                        std = traj.std(axis=0) + 1e-6
                        traj = (traj - mean) / std

                        past = traj[:past_frames]
                        future = traj[past_frames]          # next single step (shape: 3,)
                        self.data.append((past, future))

            if len(self.data) >= max_samples:
                break

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        past, future = self.data[idx]
        return (
            torch.tensor(past, dtype=torch.float32),
            torch.tensor(future, dtype=torch.float32),
        )


if __name__ == "__main__":
    model = TrajectoryTransformer()
    print(model)
    dummy = torch.randn(4, 10, 3)           # batch=4, seq=10, features=3
    out = model(dummy)
    print("Output shape:", out.shape)        # Expected: (4, 3)
