# 2048 LLM — train a transformer to play 2048

A small transformer reads the board as a sequence of 16 tokens and
predicts the next move. It learns by **imitation**: an expectimax search
teacher plays thousands of moves, and the student is trained with
cross-entropy to match the teacher's choice.

That is literally the pretraining recipe at toy scale:

| LLM pretraining | This repo |
|---|---|
| Text chopped into tokens | Board = 16 tokens (tile exponents) |
| Model outputs distribution over next token | Model outputs distribution over 4 moves |
| Cross-entropy vs the actual next token | Cross-entropy vs the teacher's move |
| More/better data → better model | More teacher games → better student |
| Constrained decoding (valid JSON etc.) | Illegal moves masked to zero probability |

## The loop (this is the whole point)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

python -m game2048.train            # round 1: 30 teacher games, train student
python -m game2048.watch            # watch it play in your terminal
python -m game2048.watch --step     # press Enter per move, see probabilities
python -m game2048.watch --challenge20   # 20-turn challenge mode
python -m game2048.train --more-data 30  # round 2: fresh teacher games, resume
python -m game2048.watch            # watch it improve
```

Every training round prints **before/after eval on fixed seeds** — avg
score and 20-turn challenge score — so improvement is a number, not a vibe.
Repeat `--more-data` as many rounds as you like; the checkpoint remembers
how many teacher games it has consumed.

Other commands:

```bash
python -m game2048.evaluate         # random vs heuristic vs student vs teacher
python -m game2048.visualize        # visualizer.html: replay + loss curve + eval
python -m game2048.watch --policy teacher   # watch the teacher play
python -m pytest tests/ -q          # engine + model tests
```

Root shims work too: `python train.py`, `python watch.py --step`.

## How it works

1. **Engine** (`src/game2048/engine.py`) — correct 2048 rules: slide,
   merge-once, spawn 2 (90%) / 4 (10%), game-over detection. Board =
   tuple of 16 exponents (0=empty, 1=2, 2=4, ..., 11=2048).
2. **Teacher** (`teacher.py`) — expectimax search (depth 2) over a
   hand-written heuristic: empty cells, corner discipline, monotonicity,
   smoothness, merge pairs. Strong player, zero learning.
3. **Student** (`model.py`) — transformer (~160k params): [CLS] + 16 cell
   tokens, position embeddings, 2 blocks, head outputs 4 move logits.
   Illegal moves are masked before softmax at inference.
4. **Training** (`train.py`) — behavior cloning. Every teacher
   (board, move) pair gets a random board symmetry (rotation/reflection)
   each epoch — 8× data over time, 1× compute per epoch.
5. **Eval** (`evaluate.py`) — seeded games, same seeds for every policy,
   plus the **20-turn challenge**: score and max tile after exactly
   20 moves. Short horizon, less luck, sensitive to early-game skill.

## Measured results

See `.context/results.md` for the numbers from the verified run
(student vs random vs heuristic vs teacher, full game + 20-turn).

## Where it breaks (honestly)

The student will be worse than the teacher. The interesting reason is
**distribution shift / compounding errors**: training boards come from the
teacher's good play; at inference the student makes one mistake, lands on
a board the teacher would never produce, and has no idea how to recover.
One error → unfamiliar state → more errors. This is the classic imitation
learning failure, and fixing it (DAgger, RL fine-tuning) is where the fun
experiments live — see `.context/concepts.md`.

## Layout

```
src/game2048/
  engine.py     game rules
  teacher.py    expectimax + heuristic
  model.py      student transformer + symmetry augmentation
  train.py      imitation training, resume / --more-data rounds
  evaluate.py   seeded eval + 20-turn challenge
  watch.py      terminal watch mode
  visualize.py  visualizer.html generator
tests/          engine merge edge cases, masking, symmetries
.context/       walkthrough, concepts, measured results — read these
```

Agents: read `AGENTS.md` first.
