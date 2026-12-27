# .context — start here

This folder explains the repo to two audiences: the owner learning
pretraining from scratch, and any AI agent working on the code.
`AGENTS.md` at the repo root points here.

## What this repo is

A complete LLM pretraining stack at toy scale, implemented from scratch:
BPE tokenizer → GPT transformer → training loop → generation → evaluation
→ visualizer. It exists so one person can *see* every moving part of
pretraining on a laptop, build real intuition, and then scale that
intuition up to how frontier labs do it.

It is **not** a production framework and not a tutorial copy-paste.
Every design choice favors readability and inspectability.

## The files

| File | Read it when |
|---|---|
| `walkthrough.md` | You want the tour: what each file does, how data flows, how to run everything, in what order to read the code |
| `components.md` | You want the six pieces explained: tokenizer, transformer, training loop, generation, evaluation, visualizer — what each means and what breaks without it |
| `concepts.md` | You want the ideas: tokens, embeddings, attention, loss, training, sampling, scaling — explained from zero, mapped to the code that implements each one |
| `learning.md` | You want the method: session structure, predict-first rule, experiments to run, what "understood" looks like at each stage |

## Suggested first hour

1. Read `concepts.md` sections 1–4 (tokens → embeddings → attention → loss).
2. Open `visualizer.html` in a browser. Look at the loss curve and the
   generation snapshots. That is the whole story in one page.
3. Follow `walkthrough.md` "Reading order" through the code.
4. Run the quickstart in the root `README.md`, then change one thing
   (vocab size, steps, or data) after predicting what will happen.
