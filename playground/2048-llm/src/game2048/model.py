"""Student: a small transformer that reads a board like a sentence.

The board is a sequence of 16 tokens (tile exponents: 0=empty, 1=2,
2=4, ...). A learned [CLS] token is prepended, position embeddings tell
the model where each cell sits, transformer blocks let cells attend to
each other, and a linear head on [CLS] outputs 4 logits — a probability
distribution over moves. Training minimizes cross-entropy against the
teacher's move: exactly the same loss as next-token prediction, with
"next move" instead of "next word".
"""
from __future__ import annotations

import torch
import torch.nn as nn

from .engine import Board, legal_moves

VOCAB = 17          # exponents 0..15 plus [CLS] = 16
CLS = 16
SEQ_LEN = 17        # [CLS] + 16 cells


class StudentTransformer(nn.Module):
    def __init__(self, d_model: int = 80, n_layer: int = 2, n_head: int = 4,
                 dropout: float = 0.1):
        super().__init__()
        self.config = dict(d_model=d_model, n_layer=n_layer, n_head=n_head,
                           dropout=dropout)
        self.token_emb = nn.Embedding(VOCAB, d_model)
        self.pos_emb = nn.Embedding(SEQ_LEN, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=4 * d_model,
            dropout=dropout, batch_first=True, activation="gelu",
        )
        self.blocks = nn.TransformerEncoder(layer, num_layers=n_layer)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 4)

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """boards: (batch, 16) long tensor of exponents -> (batch, 4) logits."""
        cls = torch.full((boards.size(0), 1), CLS, dtype=torch.long,
                         device=boards.device)
        x = torch.cat([cls, boards.clamp(max=15)], dim=1)
        x = self.token_emb(x) + self.pos_emb.weight.unsqueeze(0)
        x = self.blocks(x)
        return self.head(self.norm(x[:, 0]))

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())


@torch.no_grad()
def predict_probs(model: StudentTransformer, board: Board,
                  mask_illegal: bool = True) -> list:
    """Action probabilities for one board.

    Illegal moves (slides that change nothing) are masked to zero before
    softmax — the model never wastes a turn. This is the same trick as
    constrained decoding in LLMs: restrict the distribution to valid
    outputs. Set mask_illegal=False to see the raw distribution.
    """
    model.eval()
    x = torch.tensor([list(board)], dtype=torch.long)
    logits = model(x)[0]
    if mask_illegal:
        legal = legal_moves(board)
        mask = torch.full_like(logits, float("-inf"))
        mask[legal] = 0.0
        logits = logits + mask
    return torch.softmax(logits, dim=-1).tolist()


def student_move(model: StudentTransformer, board: Board) -> int:
    probs = predict_probs(model, board)
    return max(range(4), key=lambda a: probs[a])


# --- Board symmetries for data augmentation -------------------------------
# 2048 is symmetric under rotations/reflections of the board. Every
# teacher (board, move) pair gives 8 training pairs for free if we also
# transform the move direction. This is the single cheapest quality lever.

def _transforms():
    """Return list of (cell_permutation, action_permutation) for D4 group."""
    # Coordinate maps (r, c) -> (r', c') for the 8 symmetries of a square.
    maps = [
        lambda r, c: (r, c),            # identity
        lambda r, c: (c, 3 - r),        # rot 90
        lambda r, c: (3 - r, 3 - c),    # rot 180
        lambda r, c: (3 - c, r),        # rot 270
        lambda r, c: (r, 3 - c),        # flip horizontal
        lambda r, c: (3 - r, c),        # flip vertical
        lambda r, c: (c, r),            # transpose
        lambda r, c: (3 - c, 3 - r),    # anti-transpose
    ]
    # Action direction vectors: up, down, left, right.
    vecs = [(-1, 0), (1, 0), (0, -1), (0, 1)]
    out = []
    for f in maps:
        perm = [0] * 16
        for r in range(4):
            for c in range(4):
                r2, c2 = f(r, c)
                perm[r2 * 4 + c2] = r * 4 + c
        # Where does a direction vector point after the transform?
        # Apply f to a point and to point+vec, take the difference.
        action_perm = []
        for dr, dc in vecs:
            r0, c0 = f(1, 1)
            r1, c1 = f(1 + dr, 1 + dc)
            action_perm.append(vecs.index((r1 - r0, c1 - c0)))
        out.append((perm, action_perm))
    return out


SYMMETRIES = _transforms()


def augment(board: Board, action: int) -> list:
    """All 8 symmetric (board, action) pairs."""
    return [
        (tuple(board[perm[i]] for i in range(16)), action_perm[action])
        for perm, action_perm in SYMMETRIES
    ]
