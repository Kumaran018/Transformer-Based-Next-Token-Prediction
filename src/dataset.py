"""Dataset preparation and batching utilities for next-token prediction."""

from __future__ import annotations

from typing import Sequence

import torch
from torch.utils.data import Dataset


class NextTokenDataset(Dataset):
    """Sliding-window dataset producing (input, target) shifted token pairs."""

    def __init__(self, token_ids: Sequence[int], block_size: int) -> None:
        if len(token_ids) <= block_size:
            raise ValueError(
                f"Token sequence length ({len(token_ids)}) must exceed block_size ({block_size})."
            )
        self.data = torch.tensor(token_ids, dtype=torch.long)
        self.block_size = block_size

    def __len__(self) -> int:
        return len(self.data) - self.block_size

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.data[idx : idx + self.block_size]
        y = self.data[idx + 1 : idx + 1 + self.block_size]
        return x, y


def train_val_split(
    token_ids: Sequence[int], val_fraction: float = 0.1
) -> tuple[torch.Tensor, torch.Tensor]:
    """Split a flat token ID sequence into contiguous train and validation tensors."""
    if not 0.0 < val_fraction < 1.0:
        raise ValueError("val_fraction must be between 0 and 1.")
    data = torch.tensor(token_ids, dtype=torch.long)
    split_idx = int(len(data) * (1.0 - val_fraction))
    return data[:split_idx], data[split_idx:]


def get_batch(
    data: torch.Tensor,
    block_size: int,
    batch_size: int,
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample a random batch of (context, next-token target) pairs."""
    max_start = len(data) - block_size
    if max_start <= 0:
        raise ValueError(
            f"Data split length ({len(data)}) must be greater than block_size ({block_size})."
        )
    starts = torch.randint(0, max_start, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + 1 + block_size] for i in starts])
    return x.to(device), y.to(device)
