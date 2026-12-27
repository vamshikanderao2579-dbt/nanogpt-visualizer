# Concepts — pretraining from scratch

Each concept: the idea in plain words, why it exists, and where it lives
in this repo. Read in order; each builds on the last.

## 1. Tokens — text as numbers

Models don't read letters or words; they read **tokens**: chunks of text
from a fixed vocabulary. This repo uses Byte Pair Encoding (BPE): start
with 256 single bytes, repeatedly merge the most common adjacent pair
(`"t"+"h" → "th"`, then `"th"+"e" → "the"`) until the vocabulary reaches
512. Frequent words become one token; rare words split into pieces.
Nothing is ever unrepresentable, because bytes are the fallback.

Why it matters: vocab size trades off sequence length (bigger vocab =
fewer tokens per sentence) against embedding-table size and sparsity
(rare tokens train slowly). Frontier models use 32k–256k vocab; 512 here
so you can see every merge.

*Code:* `src/nanogpt/tokenizer.py`. *See it:* run the tokenizer module
and watch merges form; check compression (bytes per token).

## 2. Embeddings — tokens as vectors

Each token id looks up a learned vector (here: 128 numbers). A second
learned vector encodes position. Sum them and you have the model's input.
Training moves these vectors so tokens used in similar contexts end up
near each other — meaning emerges from prediction pressure, nobody
labels anything.

*Code:* `model.py` (`token_embedding`, `position_embedding`).
*See it:* visualizer section 6, embedding PCA before/after — random
scatter becomes clusters.

## 3. Attention — tokens looking at each other

The core transformer idea. Each token produces three vectors: a **query**
(what I'm looking for), a **key** (what I offer), and a **value** (what I
pass on if selected). Attention scores = query·key similarity, softmaxed
into weights, used to mix values. So "it" can pull information from the
noun it refers to, however far back.

Three details that matter:
- **Causal mask:** token *i* may only attend to tokens ≤ *i*. Otherwise
  training leaks the answer. (Tested: no future leak.)
- **Multi-head:** several attention patterns in parallel (4 here), each
  free to specialize — one tracks syntax, one tracks speaker names, etc.
- **Residual stream:** each block *adds* its output to a running stream
  instead of replacing it. This is what makes deep networks trainable,
  and it's the "highway" information travels on.

*Code:* `model.py` (attention + block). *See it:* visualizer section 4 —
per-layer, per-head heatmaps; look for diagonal patterns (previous-token
heads) and column patterns (attending to a fixed anchor token).

## 4. Loss — measuring surprise

The model outputs a probability distribution over the vocab for the next
token. **Cross-entropy loss** = −log(probability assigned to the token
that actually came next), averaged. Confident and right → near 0.
Uniform guessing over 512 tokens → ln(512) ≈ 6.24. That number is your
first diagnostic: initial loss must start there.

Perplexity = e^loss is the same thing in friendlier units: roughly "the
model is choosing among this many equally likely options." Loss 2.33 →
perplexity ≈ 10.3. Loss 6.24 → 512.

*Code:* loss computed in `model.py` forward / `train.py`.
*See it:* visualizer section 1, the loss curve.

## 5. Training — gradient descent on next-token prediction

One step: batch of token sequences → forward pass → loss → backpropagation
(compute how each of the ~0.87M parameters contributed to the loss) →
AdamW nudges every parameter a little against its gradient. Repeat
thousands of times. Learning rate schedule: warm up, then cosine-decay —
big steps early, fine-tuning steps late.

There is no other magic. Pretraining a frontier model is this loop with
more data, more parameters, more GPUs, and an enormous amount of
engineering to keep it fed and stable.

*Code:* `train.py`, `data.py`. *See it:* visualizer section 5 — which
weights actually moved (embeddings and final LayerNorm move most here).

## 6. Validation and overfitting — the honest metric

Training loss can be gamed by memorization. **Validation loss** is
measured on held-out text the model never trained on. Train ↓ + val ↓ =
learning. Train ↓ + val ↑ = memorizing.

Live demo in this repo: train on the 5KB `data/sample.txt` and watch
train loss crash to ~0.08 while val explodes to ~8.37. Same model,
not enough data. That gap is why data quantity/quality dominates
pretraining budgets.

*Code:* `data.py` split, `evaluate.py`. *See it:* the two curves
diverging in visualizer section 1 on a longer run.

## 7. Generation — sampling from the distribution

Generation is a loop: run the model, get next-token probabilities, sample
one token, append, repeat. **Temperature** scales the logits before
softmax: low = safe/repetitive, high = creative/chaotic. **Top-k** cuts
the tail: only sample among the k most likely tokens.

*Code:* `generate.py`. *See it:* visualizer sections 2–3 — snapshots at
step 0/350/700 and the temperature slider over real logits.

## 8. Scaling laws — why small experiments teach real judgment

Loss improves predictably (power-law) with parameters, data, and compute.
That's why this toy is worth studying: the *shape* of the curves, the
overfitting gap, the effect of vocab/context/width — all rhyme with
frontier behavior. What does **not** transfer: absolute numbers, emergent
abilities, and the distributed-systems engineering of feeding 10k GPUs.

Rule of thumb worth memorizing (Chinchilla): ~20 training tokens per
parameter for compute-optimal training. This repo: 0.87M params would
want ~17M tokens; it has 119k. Massively undertrained by design — which
is exactly why you can watch every stage of learning happen.

## 9. From pretraining to a useful model (the map beyond this repo)

Pretraining gives a next-token predictor, not an assistant. The full
pipeline at frontier labs:

1. **Pretraining** — this repo. Raw capability from text at scale.
2. **SFT** (supervised fine-tuning) — train on instruction/response pairs
   so it answers instead of continuing text.
3. **Preference tuning** (RLHF/DPO) — train toward outputs humans prefer.
4. **Evals** — measure capability/safety continuously; decide what ships.

Data engineering (dedup, filtering, mixing, tokenization at scale) is
where most pretraining quality is won or lost — and it's data
infrastructure work, not research magic.

## Glossary (one line each)

- **Logits** — raw scores before softmax turns them into probabilities.
- **Softmax** — converts scores to a probability distribution.
- **Context window** — max tokens the model can attend over (96 here).
- **Batch** — sequences processed together per step (24 here).
- **Epoch** — one pass over the dataset.
- **Checkpoint** — saved weights; resume or generate from it.
- **Parameters** — learned numbers (0.87M here; frontier: 10¹¹+).
- **FLOPs** — floating-point operations; the currency of compute budgets.
