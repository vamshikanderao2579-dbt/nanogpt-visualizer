"""
train.py — The pretraining loop, from scratch.

What "pretraining" actually is, stripped of mystique:

    repeat:
        grab a random chunk of text, tokenize it
        model predicts the next token at every position
        loss = how surprised it was (cross-entropy)
        backprop: compute gradient of loss w.r.t. every parameter
        optimizer nudges every parameter a tiny step downhill

A frontier run is this loop with ~10^25 FLOPs, careful data curation,
and distributed systems engineering to keep thousands of GPUs fed.
The loop itself fits on one screen. That gap — simple objective,
brutal scale engineering — is exactly the skill being fenced off.

RUN IT
------
    python -m nanogpt.train                     # tiny config, CPU-friendly
    python -m nanogpt.train --data mytext.txt   # your own corpus
    python -m nanogpt.train --steps 2000 --n-layer 6 --n-embd 256
    python -m nanogpt.generate --prompt "First Citizen:"

Watch: initial loss should be ~ln(vocab_size) (uniform guessing).
If it isn't, something is wrong before training even starts.
"""

import argparse
import math
import time
from pathlib import Path

import torch

from .data import get_batch, train_val_split
from .evaluate import estimate_loss
from .model import GPT, GPTConfig
from .tokenizer import BPETokenizer

__all__ = ["get_batch", "estimate_loss", "lr_at", "main"]


def lr_at(step: int, warmup: int, total: int, max_lr: float,
          min_lr: float) -> float:
    """
    Warmup + cosine decay — the standard pretraining schedule.
    Warmup: early gradients are huge and meaningless; ramp LR up gently
    so the model doesn't blow itself apart in step 3.
    Cosine decay: big steps while far from good, tiny steps to settle.
    """
    if step < warmup:
        return max_lr * (step + 1) / warmup
    if step >= total:
        return min_lr
    ratio = (step - warmup) / (total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


def main() -> None:
    ap = argparse.ArgumentParser(description="Pretrain a tiny GPT from scratch")
    ap.add_argument("--data", default="data/shakespeare.txt")
    ap.add_argument("--vocab", type=int, default=512)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--block-size", type=int, default=128)
    ap.add_argument("--n-layer", type=int, default=4)
    ap.add_argument("--n-head", type=int, default=4)
    ap.add_argument("--n-embd", type=int, default=128)
    ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--seed", type=int, default=1337)
    ap.add_argument("--out", default="checkpoint.pt")
    ap.add_argument("--tokenizer-out", default="tokenizer.json")
    ap.add_argument("--prompt", default="First Citizen:\n")
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}")

    # ---- 1. Tokenizer: train BPE on the corpus, encode everything ----
    text = Path(args.data).read_text(encoding="utf-8")
    tok = BPETokenizer()
    tok.train(text, vocab_size=args.vocab)
    tok.save(args.tokenizer_out)
    ids = tok.encode(text)
    print(f"corpus: {len(text)} chars -> {len(ids)} tokens "
          f"(vocab {tok.vocab_size})")

    # ---- 2. Train/val split: val loss is the number that can't lie ----
    data = torch.tensor(ids, dtype=torch.long)
    train_data, val_data = train_val_split(data, args.block_size)

    # ---- 3. Model + optimizer ----
    cfg = GPTConfig(vocab_size=tok.vocab_size, block_size=args.block_size,
                    n_layer=args.n_layer, n_head=args.n_head,
                    n_embd=args.n_embd)
    model = GPT(cfg).to(device)
    # AdamW: Adam (adaptive per-parameter step sizes) + decoupled weight
    # decay (gentle pull toward 0 = regularization). The pretraining default.
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  betas=(0.9, 0.95), weight_decay=0.1)

    print(f"expected initial loss ~ ln({tok.vocab_size}) = "
          f"{math.log(tok.vocab_size):.2f} (uniform guessing)\n")

    # ---- 4. The loop. This is pretraining. ----
    t0 = time.time()
    for step in range(args.steps):
        lr = lr_at(step, args.warmup, args.steps, args.lr, args.lr * 0.1)
        for group in optimizer.param_groups:
            group["lr"] = lr

        x, y = get_batch(train_data, args.batch_size, args.block_size, device)
        _, loss = model(x, y)          # forward: predictions + surprise
        optimizer.zero_grad(set_to_none=True)
        loss.backward()                # backprop: gradient for every parameter
        # Clip gradient norm: one bad batch shouldn't wreck the model.
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()               # nudge every parameter downhill

        if step % 50 == 0 or step == args.steps - 1:
            val = estimate_loss(model, val_data, args.batch_size,
                                args.block_size, device)
            print(f"step {step:5d} | train loss {loss.item():.3f} | "
                  f"val loss {val:.3f} | lr {lr:.2e} | "
                  f"{time.time() - t0:.0f}s")

    # ---- 5. Save + show what it learned ----
    torch.save({"model": model.state_dict(), "config": vars(cfg)}, args.out)
    print(f"\nsaved checkpoint to {args.out} "
          f"(tokenizer in {args.tokenizer_out})")

    prompt = args.prompt
    start = torch.tensor([tok.encode(prompt)], dtype=torch.long, device=device)
    out = model.generate(start, max_new_tokens=120, temperature=0.8)
    print(f"\nsample (prompt: {prompt!r}):\n")
    print(tok.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
