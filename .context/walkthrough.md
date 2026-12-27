# Walkthrough — how this repo works

## The one-sentence version

Text goes in one end as characters, gets chopped into tokens, a small
transformer learns to predict the next token, and everything else in the
repo exists to train, test, evaluate, or *visualize* that loop.

## Data flow

```
data/shakespeare.txt            raw text (200KB, public domain)
        │
        ▼
src/nanogpt/tokenizer.py        BPE: learns merges, text ↔ token ids
        │  tokenizer.json       saved merges (vocab 512)
        ▼
src/nanogpt/data.py             token stream → train/val split → batches
        │                       (x = tokens, y = x shifted by one)
        ▼
src/nanogpt/model.py            GPT: embeddings → transformer blocks → logits
        │
        ▼
src/nanogpt/train.py            loop: forward, loss, backward, AdamW step
        │  checkpoint.pt        saved weights (gitignored, regenerate anytime)
        ├──► src/nanogpt/evaluate.py   train vs validation loss, honest metric
        ├──► src/nanogpt/generate.py   sample text token by token
        └──► src/nanogpt/visualize.py  retrain with instrumentation →
                                       visualizer.html (self-contained page)
```

## File by file

### `src/nanogpt/tokenizer.py`
Byte Pair Encoding from scratch. Starts with 256 byte tokens, repeatedly
merges the most frequent adjacent pair until the vocab reaches 512.
`encode` turns text into ids, `decode` turns ids back into text —
round-trip must be lossless (tested). Run it directly to watch merges form.

### `src/nanogpt/model.py`
The GPT. Token embedding + position embedding → N transformer blocks
(each: LayerNorm → multi-head causal self-attention → residual →
LayerNorm → MLP → residual) → final LayerNorm → linear head producing
logits over the vocab. Causal mask = a token can only attend to earlier
tokens; without it the model would cheat by reading the answer.

### `src/nanogpt/data.py`
Encodes the corpus once, splits 90/10 train/validation, and serves random
batches: input `x` and target `y` = `x` shifted one position right.
That shift *is* the training signal: every position is a next-token quiz.

### `src/nanogpt/train.py`
The pretraining loop. AdamW optimizer, cosine learning-rate schedule with
warmup, periodic validation loss, checkpoint saving. Prints loss as it
goes. First printed loss should be ≈ ln(512) ≈ 6.24 — uniform guessing.
If it isn't, something is broken before training even starts.

### `src/nanogpt/evaluate.py`
Loads a checkpoint, reports train loss vs validation loss. The gap between
them is overfitting made visible. Validation loss is the number that matters.

### `src/nanogpt/generate.py`
Autoregressive sampling: feed a prompt, sample one token from the output
distribution, append it, repeat. Temperature and top-k control randomness.

### `src/nanogpt/visualize.py`
Runs a full training run with hooks: records loss history, snapshots
weights before/after, captures attention matrices, next-token logits, and
embedding vectors, then writes one self-contained `visualizer.html`.
No server, no CDN — open the file.

### `tests/`
12 tests: tokenizer round-trip/compression/save-load, model output shapes,
gradient flow, causal mask (no future leak), batch shift correctness,
LR schedule, loss actually decreases, generation extends the prompt,
top-k determinism. Run: `python -m pytest tests/ -q`.

### Root shims
`train.py`, `generate.py`, `visualize.py`, `bpe.py` at the repo root just
fix the import path and call the package. `python train.py` works without
installing anything. The real code lives in `src/nanogpt/`.

### `docs/`
`learning-path.md` — session-by-session study plan.
`experiments.md` — five guided experiments with commands.

## Reading order (for a human, ~one afternoon)

1. `tokenizer.py` — smallest file, concrete idea: text becomes numbers.
2. `data.py` — how batches and the shift-by-one target work.
3. `model.py` — the transformer. Read top to bottom; attention is the
   only hard part, and `concepts.md` section 3 explains it first.
4. `train.py` — the loop that ties it together.
5. `generate.py` — sampling; short.
6. `evaluate.py`, then `visualize.py` — instrumentation, read last.

## Run everything

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m nanogpt.tokenizer     # train BPE, inspect merges
python -m nanogpt.train         # pretrain (~2 min CPU at defaults)
python -m nanogpt.evaluate      # train vs val loss
python -m nanogpt.generate --prompt "First Citizen:"
python -m nanogpt.visualize     # regenerate visualizer.html (~5 min CPU)
python -m pytest tests/ -q      # 12 tests
```

Bring your own data: `python -m nanogpt.train --data path/to/text.txt --steps 2000`
