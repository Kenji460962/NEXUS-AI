"""Prepare next-token training batches."""
from __future__ import annotations

import torch


def split_data(ids: list[int], train_fraction: float = 0.9):
    if len(ids) < 4:
        raise ValueError("Corpus is too short; provide at least four tokens.")
    split = int(len(ids) * train_fraction)
    split = min(max(split, 2), len(ids) - 2)
    return torch.tensor(ids[:split], dtype=torch.long), torch.tensor(ids[split:], dtype=torch.long)


def get_batch(
    data: torch.Tensor, batch_size: int, block_size: int, device: torch.device
):
    if len(data) <= block_size:
        raise ValueError(
            f"Not enough tokens ({len(data)}) for block_size={block_size}. "
            "Use more training text or reduce block_size."
        )
    starts = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in starts])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in starts])
    return x.to(device), y.to(device)
