# nanoGPT from scratch — a pretraining starter

A complete, readable LLM pretraining stack at toy scale: BPE tokenizer,
GPT transformer, training loop, generation, evaluation, and a visualizer
that shows what training actually changed. No HuggingFace, no tiktoken —
every piece is implemented from scratch in ~900 lines you can read in an
afternoon.

A language model is a function: tokens in → probability distribution over
the next token out. Pretraining adjusts its parameters so the actual next
token gets high probability, over as much text as you can feed it. The
loss is cross-entropy — literally "how surprised was the model."
Frontier labs run this identical loop with ~10²⁵ FLOPs, careful data
curation, and distributed systems keeping thousands of GPUs fed. This
repo runs it on your laptop, where you can see every moving part.

**Mental model:** architecture is the *hypothesis space*, data is the
*curriculum*, the optimizer/schedule is *how it studies*, loss curves are
*the report card*. Scaling laws say the report card improves predictably
with parameters × data × compute — which is why small experiments teach
real judgment.

## Quickstart

```bash
git clone <this-repo> && cd pretraining-starter
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt        # torch (CPU build is fine) + numpy

python -m nanogpt.tokenizer            # 1. train a BPE tokenizer, see merges
python -m nanogpt.train                # 2. pretrain the tiny GPT (~2 min CPU)
python -m nanogpt.generate --prompt "First Citizen:"
python -m nanogpt.evaluate             # train vs validation loss
python -m nanogpt.visualize            # 3. train + write visualizer.html
open visualizer.html                   # loss, attention, weights, embeddings
```

> The package lives in `src/`. Either `pip install -e .` once, or prefix
> commands with `PYTHONPATH=src`. The root scripts (`train.py`,
> `generate.py`, `visualize.py`, `bpe.py`) are backward-compatible shims
> that handle the path for you: `python train.py` just works.

Sanity checks built in:

- Initial loss should print near `ln(vocab_size)` ≈ 6.24 for vocab 512 —
  uniform guessing. If yours differs wildly, stop and debug; this is the
  first diagnostic every pretraining engineer runs.
- Validation loss (held-out text) is the honest metric. A verified
  700-step visualizer run: train loss 6.26 → 2.33, val 6.27 → 2.94,
  and the samples go from character soup to Shakespeare-flavored lines.
- Contrast: the same model on the 5KB `data/sample.txt` memorizes
  (train ≈ 0.08, val ≈ 8.37). That's the data-size lesson, live.

Bring your own data anytime:

```bash
python -m nanogpt.train --data path/to/your_text.txt --steps 2000
```

## The visualizer

`visualizer.html` is a single self-contained page (no CDN, no server)
generated from a **real training run** by `nanogpt.visualize`. Six
sections, each with a plain-English "what to notice" caption:

1. **Loss curve** — train + validation loss over steps
2. **Generation snapshots** — sampled text at step 0 / mid / end
3. **Next-token predictions** — top-10 probabilities, live temperature slider
4. **Attention maps** — per-layer, per-head who-looks-at-whom heatmaps
5. **Weight changes** — before/after Δ heatmaps + per-layer change bars
6. **Embedding space** — 2D PCA of token embeddings, before vs after

A pre-generated `visualizer.html` is included so you can look before
training anything; re-run the command to regenerate it from your own run.

## Repo layout

```
src/nanogpt/
  tokenizer.py   Byte Pair Encoding from scratch — merges, encode/decode
  model.py       GPT transformer: causal attention, MLP, LayerNorm, residuals
  data.py        Corpus loading, train/val split, batching
  train.py       Pretraining loop: AdamW, warmup+cosine LR, grad clipping
  evaluate.py    Validation-loss estimation + checkpoint evaluation CLI
  generate.py    Autoregressive sampling: temperature, top-k
  visualize.py   Trains a model and emits visualizer.html from real run data
tests/           Tokenizer round-trip, model shapes/causality, training
                 smoke, generation — run with pytest
docs/
  learning-path.md   Session-by-session route (predict first, then run)
  experiments.md     5 experiments: LR, depth/width, context, vocab, data
data/
  shakespeare.txt    200KB public-domain Shakespeare excerpt (TinyShakespeare)
  sample.txt         ~5KB original text — deliberately too small; watch it overfit
train.py / generate.py / visualize.py / bpe.py
                 Backward-compatible entry-point shims
```

## Tests

```bash
pip install -e ".[dev]"    # or: pip install pytest
python -m pytest tests/ -q
```

## Learning path

Start with [docs/learning-path.md](docs/learning-path.md): tokenizer →
transformer → training loop → visualizer → the five experiments in
[docs/experiments.md](docs/experiments.md). Rule throughout: change one
variable, write your prediction down *before* running, explain the gap.
Keep the log — it becomes the actual asset.

## Data note

`data/shakespeare.txt` is an excerpt of Shakespeare's works (public
domain), in the style of the TinyShakespeare corpus. `data/sample.txt`
is original text written for this repo. Swap in any plain-text corpus
with `--data`; Project Gutenberg is a good source of public-domain books.

## License

MIT — see [LICENSE](LICENSE).
