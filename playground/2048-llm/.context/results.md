# Measured results (verified run, Dec 26–27 2026)

All numbers below are from actual runs on a shared-CPU sandbox
(1.5 cores); a normal laptop will be faster. Eval seeds: seed0=10000,
same seeds for every policy.

## Training rounds

Student: 158,884 params (d_model 80, 2 layers, 4 heads).
Teacher: expectimax depth 2. 6 epochs/round, random symmetry per epoch.

| Round | Teacher games (total) | Positions | Val loss | Val acc (top move = teacher) | Student avg score (20 eval games) | 20-turn avg score |
|---|---|---|---|---|---|---|
| 0 (untrained) | 0 | — | — | — | 673 | 54 |
| 1 | 30 | 58,477 | 1.062 | 46.8% | 3,152 | 91 |
| 2 (--more-data 30) | 60 | +55,999 | 0.983 | 54.6% | 3,287 | 94 |

Round wall time ≈ 7–8 min here (≈3 min teacher generation + ≈4.5 min
epochs + evals). Note the lesson in the table: val accuracy jumped
46.8% → 54.6% in round 2, but game score barely moved (3,152 → 3,287).
Matching the teacher on teacher-visited boards ≠ surviving your own
mistakes. That's distribution shift, measured.

## Full evaluation (30 seeded games; teacher 10 games, it's slow)

| Policy | Avg score | Median | Avg moves | Max-tile distribution | 20-turn avg score | 20-turn avg max tile | 20-turn best |
|---|---|---|---|---|---|---|---|
| random | 1,194 | 1,230 | 126 | 32×1, 64×9, 128×19, 256×1 | 85 | 16 | 32 |
| heuristic (1-ply) | 18,982 | 16,396 | 1,062 | 512×4, 1024×18, 2048×7, 4096×1 | 111 | 23 | 32 |
| **student (round 2)** | **3,372** | 2,996 | 276 | 64×2, 128×7, 256×15, 512×6 | 93 | 18 | 32 |
| teacher (expectimax d2) | 39,511 | 36,510 | 1,969 | 1024×2, 2048×5, 4096×3 | 114 | 22 | 32 |

Honest read: student ≈ 2.8× random, ≈ 9% of teacher score. It learned
real structure (usually builds a 256, sometimes 512) but compounding
errors kill it long before 1024. The 20-turn challenge is much closer
(93 vs teacher 114) because early boards resemble training boards.

## Watch / visualizer verification

- `watch --challenge20 --seed 42`: completed, score 84, max tile 16,
  probabilities + illegal masking displayed per turn.
- `visualize`: recorded student game seed 7 — score 3,264, max tile 256,
  268 moves; visualizer.html 43 KB, zero external references, JS passes
  `node --check`, embedded data parsed (269 frames, 12 history points).
- Tests: 14 passed.
