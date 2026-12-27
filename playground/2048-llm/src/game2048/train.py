"""Train the student transformer by imitation learning (behavior cloning).

Loop: teacher (expectimax) plays games -> every (board, move) pair is a
training example -> 8x symmetry augmentation -> student minimizes
cross-entropy against the teacher's move. Same loss as next-token
prediction; the "token" being predicted is a move.

Train-more workflow (the whole point):
    python -m game2048.train                      # round 1
    python -m game2048.watch                      # watch it play
    python -m game2048.train --more-data 30       # round 2: fresh teacher
                                                  # games, resume weights
    python -m game2048.watch                      # watch it improve

Each round prints before/after eval on fixed seeds, so improvement is a
number, not a vibe. Checkpoint stores weights + config + loss history +
how many teacher games it has consumed.
"""
from __future__ import annotations

import argparse
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn

from .engine import game_over, move, new_game, spawn
from .evaluate import evaluate_policy, format_eval
from .model import SYMMETRIES, StudentTransformer, student_move
from .teacher import best_move


def generate_trajectories(games: int, depth: int, seed0: int) -> tuple:
    """Teacher plays `games` games; return raw (boards, actions) arrays.
    Symmetry augmentation is applied per-epoch during training (one random
    symmetry per position per epoch), not materialized 8x."""
    boards, actions = [], []
    t0 = time.time()
    for g in range(games):
        rng = random.Random(seed0 + g)
        board = new_game(rng)
        while not game_over(board):
            action = best_move(board, depth)
            boards.append(board)
            actions.append(action)
            board, _, _ = move(board, action)
            board = spawn(board, rng)
        if (g + 1) % 10 == 0 or g == games - 1:
            print(f"  teacher game {g + 1}/{games}  "
                  f"({len(actions)} positions, {time.time() - t0:.0f}s)", flush=True)
    return (np.array(boards, dtype=np.int64),
            np.array(actions, dtype=np.int64))


def train_epochs(model, boards, actions, epochs: int, lr: float,
                 batch: int = 1024, seed: int = 0) -> list:
    """Returns per-epoch (train_loss, accuracy). Accuracy = how often the
    student's top move equals the teacher's."""
    rng = np.random.default_rng(seed)
    n = len(boards)
    split = int(0.92 * n)
    perm = rng.permutation(n)
    boards, actions = boards[perm], actions[perm]
    b_tr, a_tr = boards[:split], actions[:split]
    x_va = torch.tensor(boards[split:])
    y_va = torch.tensor(actions[split:])
    cell_perms = np.array([p for p, _ in SYMMETRIES])      # (8, 16)
    action_perms = np.array([p for _, p in SYMMETRIES])    # (8, 4)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        # One random symmetry per position this epoch: 8x data over time,
        # 1x compute per epoch.
        sym = rng.integers(0, 8, size=len(b_tr))
        b_aug = b_tr[np.arange(len(b_tr))[:, None], cell_perms[sym]]
        a_aug = action_perms[sym, a_tr]
        x_tr = torch.tensor(b_aug)
        y_tr = torch.tensor(a_aug)
        order = torch.randperm(len(x_tr))
        total_loss, total_correct = 0.0, 0
        for i in range(0, len(x_tr), batch):
            idx = order[i:i + batch]
            logits = model(x_tr[idx])
            loss = loss_fn(logits, y_tr[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(idx)
            total_correct += (logits.argmax(1) == y_tr[idx]).sum().item()
        sched.step()
        model.eval()
        with torch.no_grad():
            va_logits = torch.cat([model(x_va[i:i + batch])
                                   for i in range(0, len(x_va), batch)])
            va_loss = loss_fn(va_logits, y_va).item()
            va_acc = (va_logits.argmax(1) == y_va).float().mean().item()
        row = {"epoch": epoch + 1,
               "train_loss": total_loss / len(x_tr),
               "train_acc": total_correct / len(x_tr),
               "val_loss": va_loss, "val_acc": va_acc}
        history.append(row)
        print(f"  epoch {epoch + 1:>2}/{epochs}  train loss {row['train_loss']:.3f} "
              f"acc {row['train_acc']:.1%}  |  val loss {va_loss:.3f} acc {va_acc:.1%}")
    return history


def quick_eval(model, games: int = 20) -> dict:
    return evaluate_policy(lambda b, r: student_move(model, b),
                           games=games, seed0=10_000)


def main() -> None:
    ap = argparse.ArgumentParser(description="Train / train-more the 2048 student")
    ap.add_argument("--games", type=int, default=30,
                    help="teacher games for a fresh run (default 30)")
    ap.add_argument("--more-data", type=int, default=0, metavar="N",
                    help="resume from checkpoint and train on N fresh teacher games")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--depth", type=int, default=2, help="teacher expectimax depth")
    ap.add_argument("--lr", type=float, default=None,
                    help="default 2e-3 fresh, 7e-4 when resuming")
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--eval-games", type=int, default=20)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    resume = args.more_data > 0
    if resume and not os.path.exists(args.checkpoint):
        raise SystemExit(f"--more-data needs an existing checkpoint at "
                         f"{args.checkpoint}; run without it first for round 1")

    if resume:
        ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model = StudentTransformer(**ckpt["config"])
        model.load_state_dict(ckpt["model"])
        history = ckpt.get("history", [])
        total_games = ckpt.get("total_teacher_games", 0)
        round_no = ckpt.get("round", 1) + 1
        games = args.more_data
        print(f"Round {round_no}: resuming from {args.checkpoint} "
              f"({total_games} teacher games so far), +{games} fresh games")
    else:
        model = StudentTransformer()
        history, total_games, round_no = [], 0, 1
        games = args.games
        print(f"Round 1: fresh student ({model.num_params():,} params), "
              f"{games} teacher games")

    print("Before:")
    before = quick_eval(model, args.eval_games)
    print(" ", format_eval("student", before))

    seed0 = 50_000 + total_games * 1000  # fresh teacher seeds each round
    print(f"Generating teacher trajectories (expectimax depth {args.depth})...")
    boards, actions = generate_trajectories(games, args.depth, seed0)
    print(f"Dataset: {len(actions)} teacher positions "
          f"(random symmetry augmentation each epoch)")

    lr = args.lr if args.lr is not None else (7e-4 if resume else 2e-3)
    round_history = train_epochs(model, boards, actions, args.epochs,
                                 lr, seed=args.seed + round_no)
    for row in round_history:
        row["round"] = round_no
    history.extend(round_history)
    total_games += games

    print("After:")
    after = quick_eval(model, args.eval_games)
    print(" ", format_eval("student", after))
    print(f"  avg score {before['avg_score']:.0f} -> {after['avg_score']:.0f}   "
          f"20-turn score {before['challenge20_avg_score']:.0f} -> "
          f"{after['challenge20_avg_score']:.0f}")

    torch.save({"model": model.state_dict(), "config": model.config,
                "history": history, "total_teacher_games": total_games,
                "round": round_no,
                "last_eval": {k: v for k, v in after.items()}},
               args.checkpoint)
    print(f"Saved {args.checkpoint} (round {round_no}, "
          f"{total_games} teacher games total)")
    print("Watch it:  python -m game2048.watch")
    print(f"Train more: python -m game2048.train --more-data {games}")


if __name__ == "__main__":
    main()
