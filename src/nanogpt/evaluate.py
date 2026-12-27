"""Validation loss estimation and checkpoint evaluation.

    python -m nanogpt.evaluate --checkpoint checkpoint.pt

Val loss on held-out text is the honest progress metric: train loss
alone lies via memorization.
"""

import argparse

import torch

from .data import get_batch, load_corpus, train_val_split
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, batch_size: int,
                  block_size: int, device: str = "cpu",
                  eval_iters: int = 20) -> float:
    """Average loss over fresh batches."""
    model.eval()
    losses = []
    for _ in range(eval_iters):
        x, y = get_batch(data, batch_size, block_size, device)
        _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate a checkpoint's val loss")
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--tokenizer", default="tokenizer.json")
    ap.add_argument("--data", default="data/shakespeare.txt")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--eval-iters", type=int, default=50)
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = BPETokenizer.load(args.tokenizer)
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=True)
    cfg = GPTConfig(**ckpt["config"])
    model = GPT(cfg).to(device)
    model.load_state_dict(ckpt["model"])

    data = load_corpus(args.data, tok)
    train_data, val_data = train_val_split(data, cfg.block_size)
    train = estimate_loss(model, train_data, args.batch_size,
                          cfg.block_size, device, args.eval_iters)
    val = estimate_loss(model, val_data, args.batch_size,
                        cfg.block_size, device, args.eval_iters)
    print(f"train loss {train:.3f} | val loss {val:.3f} "
          f"(uniform guessing = {torch.log(torch.tensor(float(cfg.vocab_size))):.2f})")


if __name__ == "__main__":
    main()
