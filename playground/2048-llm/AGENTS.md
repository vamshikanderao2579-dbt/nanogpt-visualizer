# AGENTS.md — guidance for AI agents working on this repo

Read `.context/` before changing anything.

1. `.context/walkthrough.md` — file tour, data flow, commands, train-more loop
2. `.context/concepts.md` — imitation learning, distribution shift, improvement levers, predict-first experiments
3. `.context/results.md` — measured numbers from verified runs (update after re-running)

## Rules

- **This is a fun, practical learning project** inside the pretraining
  playground. It is self-contained: never import from the `nanogpt`
  package, keep dependencies to torch + numpy.
- **Terminal watch mode is the primary UI.** `python -m game2048.watch`
  must always work after training. The HTML visualizer is a bonus.
- **Checkpoint compatibility:** `checkpoint.pt` stores model weights,
  config, loss history, round, and total teacher games. `--more-data`
  resume must keep working across changes; if you change the model
  architecture, say so loudly — old checkpoints will break.
- **Tests must pass:** `python -m pytest tests/ -q` after any change.
  Engine merge logic is sacred — add tests for edge cases you touch.
- **Real numbers only.** Report measured eval results from runs you
  actually executed, with seeds/game counts. Never invent scores.
- **Predict before explaining** when teaching: ask the owner to predict
  the effect of a change (more data, deeper teacher, DAgger) before
  running it.
- Keep defaults laptop-friendly: a training round should finish in
  minutes on CPU.
