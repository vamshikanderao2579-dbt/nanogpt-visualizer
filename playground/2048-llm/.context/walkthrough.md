# Walkthrough — how this project works

## One sentence

A search algorithm that already plays 2048 well generates (board → move)
examples; a small transformer learns to imitate it; you watch the student
play in your terminal, feed it more teacher games, and watch the numbers
climb.

## Data flow

```
engine.py     board = 16 exponents, slide/merge/spawn rules
    │
teacher.py    expectimax(depth 2) + heuristic → strong move for any board
    │         plays N games, records every (board, move)
    ▼
model.py      augment: 8 symmetries per pair (rotations/reflections)
    │         student transformer: [CLS]+16 tokens → 4 move logits
    ▼
train.py      cross-entropy vs teacher move, AdamW, checkpoint.pt
    │         --more-data N = fresh teacher games + resume weights
    ├──► watch.py      terminal replay: board, move, probabilities
    ├──► evaluate.py   seeded games + 20-turn challenge, all policies
    └──► visualize.py  visualizer.html replay + loss curve + eval table
```

## File by file

- **`engine.py`** — rules only, no ML. `move(board, action)` returns
  (new_board, gained, moved); merge-once is the subtle rule and it's
  unit-tested. Actions: 0 up, 1 down, 2 left, 3 right.
- **`teacher.py`** — heuristic (empty cells, corner, monotonicity,
  smoothness, merge pairs) + expectimax. Player nodes maximize, chance
  nodes average over spawns. Depth 1 = greedy heuristic baseline,
  depth 2 = teacher. Wide-open boards use a leaf approximation so
  generation stays fast.
- **`model.py`** — student transformer and symmetry augmentation.
  `predict_probs` masks illegal moves to zero — constrained decoding.
- **`train.py`** — the train-more loop. Prints before/after eval every
  round. Checkpoint carries history so the loss curve spans rounds.
- **`evaluate.py`** — `play_game` / `evaluate_policy`, fixed seeds,
  20-turn challenge snapshot inside every game.
- **`watch.py`** — terminal UI. `--step`, `--speed`, `--challenge20`,
  `--policy student|teacher|heuristic|random`, `--seed`.
- **`visualize.py`** — records one student game with probabilities,
  embeds it + loss history + eval table into one HTML file.

## The loop you actually run

```bash
python -m game2048.train                 # round 1 (~minutes: teacher gen + epochs)
python -m game2048.watch --step          # inspect: where does it hesitate?
python -m game2048.watch --challenge20   # 20-turn score, feel the early game
python -m game2048.train --more-data 30  # round 2, before/after printed
python -m game2048.evaluate              # full comparison table
python -m game2048.visualize             # shareable replay page
```

Predict before each round: how much will avg score move? Does the
20-turn score improve faster than full-game score? (It usually does —
early boards look like training boards; late boards are where
distribution shift bites.)
