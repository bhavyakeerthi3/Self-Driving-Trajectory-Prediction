"""
train_transformer.py
--------------------
Training script for the Transformer trajectory prediction model (PyTorch).

Steps:
  1. Load the Argoverse tracking JSON dataset via ArgoverseDataset.
  2. Instantiate the TrajectoryTransformer model.
  3. Train with Adam optimizer + StepLR learning rate schedule.
  4. Save the trained model weights.

Usage:
    python src/train/train_transformer.py --data_path /path/to/track_labels_amodal
"""

import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

import sys, os
sys.path.append(os.path.join(os.path.dirname(__file__), "../.."))

from src.models.transformer_model import TrajectoryTransformer, ArgoverseDataset


def train(
    data_path: str,
    output_model_path: str = "trajectory_transformer.pth",
    past_frames: int = 10,
    future_frames: int = 1,
    batch_size: int = 32,
    num_epochs: int = 10,
    learning_rate: float = 0.001,
    lr_step_size: int = 3,
    lr_gamma: float = 0.7,
    max_samples: int = 500,
):
    # ── Dataset & DataLoader ──────────────────────────────────────────────────
    dataset = ArgoverseDataset(
        folder_path=data_path,
        past_frames=past_frames,
        future_frames=future_frames,
        max_samples=max_samples,
    )
    if len(dataset) == 0:
        print("❌ No valid samples found. Check your data path and JSON structure.")
        return

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    print(f"✅ Dataset loaded: {len(dataset)} samples.")

    # ── Model, optimiser, loss ────────────────────────────────────────────────
    model = TrajectoryTransformer()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.L1Loss()  # MAE loss
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_step_size, gamma=lr_gamma
    )

    # ── Training loop ─────────────────────────────────────────────────────────
    for epoch in range(num_epochs):
        model.train()
        total_loss = 0.0

        for past_traj, future_traj in dataloader:
            optimizer.zero_grad()
            output = model(past_traj)           # (B, 3)
            loss = criterion(output, future_traj)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        scheduler.step()
        avg_loss = total_loss / len(dataloader)
        print(
            f"Epoch [{epoch + 1}/{num_epochs}]  "
            f"Loss: {avg_loss:.6f}  "
            f"LR: {scheduler.get_last_lr()[0]:.6f}"
        )

    # ── Save model ────────────────────────────────────────────────────────────
    torch.save(model.state_dict(), output_model_path)
    print(f"✅ Model training complete and saved as '{output_model_path}'.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train Transformer trajectory prediction model.")
    parser.add_argument("--data_path",   required=True,  help="Path to Argoverse track_labels_amodal folder.")
    parser.add_argument("--output",      default="trajectory_transformer.pth", help="Output .pth path.")
    parser.add_argument("--epochs",      type=int, default=10)
    parser.add_argument("--batch_size",  type=int, default=32)
    parser.add_argument("--max_samples", type=int, default=500)
    args = parser.parse_args()

    train(
        data_path=args.data_path,
        output_model_path=args.output,
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        max_samples=args.max_samples,
    )
