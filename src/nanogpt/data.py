"""Data loading and batching for pretraining.

A training batch is just random windows of token ids: x is a window,
y is the same window shifted by one. Every position is a supervised
example — "given everything up to here, predict the next token."
"""

from pathlib import Path

import torch

from .tokenizer import BPETokenizer


def load_corpus(path: str | Path, tokenizer: BPETokenizer) -> torch.Tensor:
    text = Path(path).read_text(encoding="utf-8")
    return torch.tensor(tokenizer.encode(text), dtype=torch.long)


def train_val_split(data: torch.Tensor, block_size: int,
                    val_frac: float = 0.1) -> tuple[torch.Tensor, torch.Tensor]:
    """Hold out the tail as validation — the number that can't lie."""
    n = int((1 - val_frac) * len(data))
    train_data, val_data = data[:n], data[n:]
    if len(val_data) <= block_size + 1:
        val_data = train_data  # corpus too small to hold out; be aware
    return train_data, val_data


def get_batch(data: torch.Tensor, batch_size: int, block_size: int,
              device: str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[i:i + block_size] for i in ix])
    y = torch.stack([data[i + 1:i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
