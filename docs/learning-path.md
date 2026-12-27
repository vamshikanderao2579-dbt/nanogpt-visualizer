# Learning path

A session-by-session route through the repo. Rule for every session:
**predict first, then run.** Write down what you expect before executing —
the gap between prediction and result is where the learning lives.

## Session 1 — Tokenizer (~30 min, no torch needed)

```bash
python -m nanogpt.tokenizer                 # merges + compression on data/sample.txt
python -m nanogpt.tokenizer --vocab 300     # then --vocab 2000; compare
```

Read `src/nanogpt/tokenizer.py`. Be able to explain: why byte-level
(no unknown tokens, ever), why merge *order* is priority, and what
bytes/token compression buys you. Predict before running: if vocab
doubles on tiny data, what happens to compression — and what breaks?

## Session 2 — Transformer (~1 hr, reading)

Read `src/nanogpt/model.py` top to bottom. Be able to explain out loud:
Q/K/V, the causal mask, residual connections, pre-LayerNorm, weight
tying, and why attention scores are scaled by √head_dim.

## Session 3 — Training loop (~1 hr, hands on)

```bash
python -m nanogpt.train                     # baseline: watch loss fall from ~6.24
python -m nanogpt.generate --prompt "First Citizen:"
python -m nanogpt.evaluate                  # train vs val loss of the checkpoint
```

Sanity check first: initial loss ≈ ln(vocab) = uniform guessing. Then
break it — `--lr 3e-4` and `--lr 3e-2` (Experiment 1 in
[experiments.md](experiments.md)).

## Session 4 — Visualizer (~30 min)

```bash
python -m nanogpt.visualize                 # trains ~700 steps, writes visualizer.html
open visualizer.html                        # or just double-click it
```

Walk the six sections: loss curve → generation snapshots → next-token
probabilities (drag the temperature) → attention maps (switch layers
and heads) → weight deltas → embedding space before/after. For each:
what did you predict, what do you see?

## Session 5+ — Experiments (a weekend)

All five in [experiments.md](experiments.md): learning rate, depth vs
width, context length, vocab size, data size. One variable at a time,
prediction written first, log kept. The log is the asset.

## Scaling up after the starter

- **TinyStories** (~2GB synthetic children's stories): a 10–30M param
  model writes coherent English. A few hours on one rented GPU,
  single-digit dollars.
- **FineWeb / FineWeb-Edu subset**: real web text, quality-filtered.
  50–125M params (GPT-2-small scale) on ~1–2B tokens to feel genuine
  scaling-law behavior; roughly a day on an A100/H100-class rental.
- Then the systems layer: mixed precision, gradient accumulation,
  `torch.compile`, FlashAttention, distributed data parallel. Keeping
  GPUs fed is a data-engineering problem wearing a lab coat.

Estimates only — verify rental prices before paying. The starter and
all experiments run free on a laptop CPU.
