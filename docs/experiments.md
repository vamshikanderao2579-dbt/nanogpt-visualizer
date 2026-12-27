# Experiments — where the learning actually happens

Reading the code teaches you the architecture. Running these teaches you
*pretraining judgment* — the thing frontier labs actually pay for.
Rule for every experiment: change ONE variable, write down your prediction
BEFORE running, then explain the gap. Keep a log; it becomes interview gold.

Baseline first:
```bash
python -m nanogpt.train    # record final train/val loss + sample quality
```

---

## 1. Learning rate — the dial that breaks everything
```bash
python -m nanogpt.train --lr 3e-4     # 10x too low
python -m nanogpt.train --lr 3e-2     # 10x too high
```
**Observe:** Too low = loss crawls, model underfits. Too high = loss
spikes/NaN or bounces and never settles. The baseline 3e-3 works because
this is a tiny model; frontier runs use ~1e-4 to 3e-4 because big models
are more fragile. *Lesson: LR must shrink as models grow — one reason
scaling is an empirical science, not a formula.*

## 2. Depth vs width — where do parameters earn their keep?
```bash
python -m nanogpt.train --n-layer 2 --n-embd 128    # shallow
python -m nanogpt.train --n-layer 8 --n-embd 128    # deep
python -m nanogpt.train --n-layer 4 --n-embd 256    # wide
```
**Observe:** Compare val loss per parameter (printed at startup).
Depth buys compositional reasoning; width buys memorization capacity.
On this tiny corpus the bigger models will overfit — train loss dives,
val loss turns back up. *Lesson: parameters without data are a liability.
This is the Chinchilla tradeoff in miniature (~20 tokens per parameter
is the famous rule of thumb; you are running far below it on purpose).*

## 3. Context length — what does the model actually use?
```bash
python -m nanogpt.train --block-size 32
python -m nanogpt.train --block-size 256
```
**Observe:** Short context = model can't use sentence-level structure,
samples ramble locally. Long context on tiny data = slower steps, little
gain. *Lesson: context is only worth paying for if the data has
long-range structure worth modeling. Attention cost grows with T² —
that quadratic is why long-context is an engineering arms race.*

## 4. Tokenizer vocab — the invisible hyperparameter
```bash
python -m nanogpt.tokenizer --vocab 300
python -m nanogpt.tokenizer --vocab 2000
python -m nanogpt.train --vocab 300
python -m nanogpt.train --vocab 2000
```
**Observe:** Bytes/token compression, longest tokens learned, then val
loss. Small vocab = long sequences, model must spell everything.
Large vocab = short sequences but a fat embedding table and rare tokens
that barely train. *Lesson: vocab size trades sequence length against
embedding parameters and token frequency. Labs agonize over this;
multilingual/code coverage pushes vocab up (GPT-4 ~100k, Llama 3 128k).*

## 5. Data size — the real scaling lever
Same model, starved vs fed:
```bash
python -m nanogpt.train --data data/sample.txt --steps 200   # 5KB: watch it memorize
python -m nanogpt.train                                      # 200KB default: watch it learn
```
Verified Dec 22, 2026: 5KB run ends train 0.08 / val 8.37 (worse than
random on held-out text); 200KB default ends train 3.72 / val 3.87.
**Observe:** With less data, val loss bottoms out earlier and rises
(overfitting/memorization). More steps stop helping. *Lesson: this is
why labs fight over data — quality, dedup, filtering, mixtures.
Compute without data just memorizes. Your data-engineering background
is directly the scarce skill here.*

---

## Stretch experiments (when the above feel easy)
- **Remove the causal mask** in `src/nanogpt/model.py` and watch loss collapse to
  near-zero while generation becomes garbage. You will never forget
  why the mask exists.
- **Remove weight tying** (`self.head.weight = self.tok_emb.weight`)
  and measure the val-loss cost.
- **Temperature sweep** in `nanogpt.generate`: 0.2 / 0.8 / 1.2 on the same
  checkpoint. Connect it to every "creativity" slider you've seen.
- **Train on your own text** — your notes, a public-domain book from
  Project Gutenberg — and watch the model absorb the style.
