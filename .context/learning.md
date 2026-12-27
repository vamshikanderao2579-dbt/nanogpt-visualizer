# Learning — how to use this repo to actually understand pretraining

## The method: predict first

Understanding = being able to predict what the system will do before it
does it. So every session follows the same loop:

1. **Predict** — write down a number or outcome *before* running anything.
   ("Initial loss will be ~6.24." "Doubling vocab will hurt val loss
   because the data is small.")
2. **Run** — execute the training/experiment.
3. **Compare** — where prediction and reality differ is exactly where
   the learning is. Explain the gap in one or two sentences.
4. **Log** — one line in your notes: prediction, result, explanation.

Being wrong is the mechanism, not a failure. A session with no wrong
predictions was too easy.

## Session plan

| # | Topic | Do | You understand it when… |
|---|---|---|---|
| 1 | Tokenizer | Read `tokenizer.py`, run it, inspect merges | You can predict how a new word will split, and what doubling vocab does to compression vs sparsity |
| 2 | Loss & training loop | Read `data.py` + `train.py`, run training | You can explain the shift-by-one target and why initial loss ≈ ln(vocab) |
| 3 | Attention | Read `model.py`, study visualizer attention maps | You can explain Q/K/V, the causal mask, and point at a head and say what it's doing |
| 4 | Overfitting | Train on `data/sample.txt` vs Shakespeare | You can predict the train/val gap from dataset size before running |
| 5 | Generation | Play with temperature/top-k in `generate.py` + visualizer slider | You can predict output character from temperature before sampling |
| 6 | Scaling intuition | Vary width/depth/steps, plot val loss | You can reason about params × data × compute tradeoffs with Chinchilla's ~20 tokens/param |
| 7 | Data side | Dedup/chunk/mix experiments on your own text | You can explain why data quality beats model tweaks at fixed compute |

`docs/learning-path.md` has the detailed session scripts;
`docs/experiments.md` has five guided experiments with commands.

## Experiments worth running (predict first, always)

- Vocab 512 → 256 → 1024: compression, initial loss, final val loss?
- Context 96 → 32: what breaks in generation? Which attention patterns vanish?
- Remove the causal mask (in a branch): train loss craters — why is that cheating, and why does generation then fail?
- Learning rate 10x too high / 10x too low: what do the curves look like?
- Train on your own text (chat logs, code, articles): what does the model memorize first?

## For agents teaching from this repo

- Ask for the owner's prediction before running or explaining results.
- Explain with the visualizer open: point at the actual curve/heatmap.
- One concept per session. Depth over coverage.
- Connect each concept upward: "here's the toy version; here's what
  changes at frontier scale; here's the job that owns that problem."
- Never do the owner's coding drills for them. Scaffolding and review
  yes; writing the solution no.
