# Components — what each piece means, in plain words

The six pieces of this repo, what each one *is*, why it exists, what
breaks without it, and the frontier-scale version of the same job.
Read alongside `concepts.md` (the ideas) and `walkthrough.md` (the files).

## 1. BPE tokenizer — the translator at the border

**What it is:** The piece that turns raw text into numbers (token ids)
and back. Byte Pair Encoding learns which character chunks occur together
most often and merges them into single tokens: `t+h → th`, `th+e → the`.
Vocab here: 512 tokens. Frontier models: 32k–256k.

**Why it exists:** Neural networks do math on numbers, not letters.
Someone has to decide the units. Too small (single characters) and
sequences get very long — attention cost grows with the square of length.
Too big and rare tokens barely train. BPE is the compromise every modern
LLM uses in some form.

**What breaks without it / when it's bad:** Weird token splits cause real
model blind spots — trouble counting letters in a word, arithmetic quirks,
worse performance in languages whose text splits into many fragments
(higher cost, shorter effective context). Tokenizer choice is a product
decision, not a detail.

**Your angle:** Tokenization at scale is data-infrastructure work —
streaming terabytes through BPE efficiently, versioning vocabularies,
keeping train/serve tokenization identical. That's a pretraining
data-infra job description line.

*Code:* `src/nanogpt/tokenizer.py` · *Concepts:* §1

## 2. GPT transformer — the brain

**What it is:** A stack of identical blocks. Each block: attention
(tokens exchange information) + MLP (each token thinks privately),
wrapped in LayerNorm and residual connections. Input: token ids.
Output: a score (logit) for every vocab token = "what comes next?"

**Why it exists:** Before transformers, models read text sequentially
and forgot. Attention lets every token look at every earlier token
directly, in parallel — which is both smarter and, crucially, trainable
on GPUs at massive scale. Parallelism is why this architecture won.

**What breaks without it:** Nothing else scales. But inside it, details
matter: remove the causal mask and the model cheats; remove residuals
and deep stacks won't train; remove LayerNorm and activations explode.

**Your angle:** You don't need to invent architectures. You need to
reason about capacity: width vs depth vs context, memory math
(parameters × bytes, KV cache size), and why inference cost is dominated
by memory bandwidth, not arithmetic.

*Code:* `src/nanogpt/model.py` · *Concepts:* §2–3

## 3. Training loop — the teacher

**What it is:** The cycle that turns a random network into a model:
batch → forward → loss → backward (gradients) → optimizer step. Plus the
supporting cast: learning-rate schedule (warmup + cosine decay),
gradient clipping, checkpointing, periodic validation.

**Why it exists:** The architecture is just a hypothesis space — a space
of possible functions. The training loop is the search process that finds
the function which predicts text well. Data is the curriculum; the loop
is how it studies.

**What breaks without it / when it's bad:** LR too high → loss explodes
to NaN. Too low → glacial learning. No warmup → early instability.
No checkpointing → a crash at hour 900 loses everything. At frontier
scale, most of the engineering is keeping this loop alive and fed:
data loading, distributed gradient sync, fault recovery.

**Your angle:** This is a data-pipeline reliability problem wearing an
ML costume — exactly-once delivery, backfills, lineage, monitoring.
Your home turf, pointed at GPUs.

*Code:* `src/nanogpt/train.py`, `data.py` · *Concepts:* §5

## 4. Generation — the model talking

**What it is:** Using the trained model to produce text: predict next
token distribution → sample one token → append → repeat. Temperature
controls randomness; top-k/top-p trim the unlikely tail.

**Why it exists:** Training teaches prediction; generation is prediction
in a loop. Every chat response you've ever seen is this loop, plus
post-training to make the continuations helpful instead of merely plausible.

**What breaks without it / when it's bad:** Greedy decoding (always pick
top token) loops repetitively. Temperature too high → word salad.
And errors compound: one bad token becomes context for the next —
autoregressive drift is why long generations wander.

**Your angle:** Serving generation cheaply is an infra problem: KV cache
management, batching, speculative decoding, quantization. Cost per token
is a business metric you can compute.

*Code:* `src/nanogpt/generate.py` · *Concepts:* §7

## 5. Evaluation — the honest report card

**What it is:** Measuring what the model actually learned, on data it
never trained on. Here: validation loss. At frontier scale: benchmark
suites, human preference evals, safety evals, contamination checks.

**Why it exists:** Training loss lies — a model can memorize. Without
held-out evaluation you cannot tell learning from overfitting, cannot
compare two runs, and cannot decide what to ship. Every serious claim
about a model rests on evals.

**What breaks without it:** You ship the checkpoint that memorized best.
Benchmark contamination (test data leaking into training) silently
inflates scores — a data-lineage failure.

**Your angle:** Evals are measurement infrastructure: datasets, scoring
pipelines, regression tracking, A/B discipline. Analytics engineering,
pointed at models instead of articles.

*Code:* `src/nanogpt/evaluate.py` · *Concepts:* §6

## 6. Visualizer — seeing inside

**What it is:** Instrumentation that records a real training run — loss
curves, weight changes, attention maps, next-token probabilities,
embedding geometry — and renders it as one self-contained web page.

**Why it exists:** Logs are numbers; understanding is pictures. The loss
curve shows learning vs memorizing. Attention maps show heads
specializing. Weight deltas show which parts of the network did the work.
Embedding PCA shows meaning organizing itself.

**What breaks without it:** You fly blind. At frontier scale this becomes
training observability: loss-spike detection, gradient-norm dashboards,
data-mix attribution — the difference between catching a bad run at hour
2 vs hour 200.

**Your angle:** Observability for training runs is platform work —
metrics pipelines, alerting, dashboards. You already build this shape of
thing; the domain is new, the craft isn't.

*Code:* `src/nanogpt/visualize.py` → `visualizer.html` · *Concepts:* §4–6

## How they compose

```
tokenizer ─► data ─► transformer ─► training loop ─► checkpoint
   ▲                        │              │              │
   │                        ▼              ▼              ├─► generation
   └──── decode ◄──── logits/loss    evaluation          └─► visualizer
```

Remove any one and the system stops being a pretraining stack.
Understand all six at toy scale and you understand the shape of every
frontier training program — the differences are scale, data quality,
and distributed-systems engineering, not new magic.
