"""Terminal watch mode: see the student play, move by move.

    python -m game2048.watch                  # student, auto-play
    python -m game2048.watch --step           # press Enter per move
    python -m game2048.watch --speed 0.05     # fast
    python -m game2048.watch --challenge20    # stop after 20 turns
    python -m game2048.watch --policy teacher # watch the teacher instead
    python -m game2048.watch --seed 42        # same game every time

Each frame: ASCII board, turn, score, max tile, the move chosen, and the
model's probability for every move (illegal moves shown as --).
"""
from __future__ import annotations

import argparse
import random
import time

from .engine import (ACTION_NAMES, game_over, legal_moves, max_tile, move,
                     new_game, spawn, tile_value)
from .teacher import best_move, heuristic_move, random_move

ARROWS = {"up": "↑", "down": "↓", "left": "←", "right": "→"}


def render_frame(board, turn: int, score: int, action=None, probs=None) -> str:
    lines = []
    lines.append(f"Turn {turn}   Score {score}   Max tile {max_tile(board)}")
    lines.append("+" + "------+" * 4)
    for r in range(4):
        cells = []
        for c in range(4):
            v = tile_value(board[r * 4 + c])
            cells.append(f"{v:^6}" if v else "  .   ")
        lines.append("|" + "|".join(cells) + "|")
        lines.append("+" + "------+" * 4)
    if action is not None:
        name = ACTION_NAMES[action]
        lines.append(f"Move: {ARROWS[name]} {name}")
    if probs is not None:
        legal = set(legal_moves(board))
        parts = []
        for a, name in enumerate(ACTION_NAMES):
            if a in legal:
                bar = "█" * int(probs[a] * 20)
                parts.append(f"  {ARROWS[name]} {name:<5} {probs[a]:5.1%} {bar}")
            else:
                parts.append(f"  {ARROWS[name]} {name:<5}   --   (illegal)")
        lines.extend(parts)
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Watch a 2048 policy play in the terminal")
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--policy", choices=["student", "teacher", "heuristic", "random"],
                    default="student")
    ap.add_argument("--seed", type=int, default=None, help="default: random each run")
    ap.add_argument("--speed", type=float, default=0.35,
                    help="seconds between moves (default 0.35)")
    ap.add_argument("--step", action="store_true", help="press Enter for each move")
    ap.add_argument("--challenge20", action="store_true",
                    help="stop after 20 turns and report the challenge score")
    ap.add_argument("--max-turns", type=int, default=None)
    ap.add_argument("--depth", type=int, default=2, help="teacher depth")
    ap.add_argument("--no-clear", action="store_true", help="don't clear screen between moves")
    args = ap.parse_args()

    seed = args.seed if args.seed is not None else random.randrange(1_000_000)
    rng = random.Random(seed)

    model = None
    if args.policy == "student":
        from .evaluate import load_student
        try:
            model, _, ckpt = load_student(args.checkpoint)
        except FileNotFoundError:
            raise SystemExit(f"No checkpoint at {args.checkpoint}. "
                             f"Train first: python -m game2048.train")
        print(f"Student checkpoint: round {ckpt.get('round', '?')}, "
              f"{ckpt.get('total_teacher_games', '?')} teacher games")

    def choose(board):
        if args.policy == "student":
            from .model import predict_probs
            probs = predict_probs(model, board)
            return max(range(4), key=lambda a: probs[a]), probs
        if args.policy == "teacher":
            return best_move(board, args.depth), None
        if args.policy == "heuristic":
            return heuristic_move(board), None
        return random_move(board, rng), None

    max_turns = 20 if args.challenge20 else args.max_turns
    board = new_game(rng)
    score = turn = 0
    print(f"Policy: {args.policy}   Seed: {seed}"
          + ("   [20-turn challenge]" if args.challenge20 else ""))
    while not game_over(board):
        if max_turns is not None and turn >= max_turns:
            break
        action, probs = choose(board)
        if not args.no_clear:
            print("\033[H\033[J", end="")
        print(render_frame(board, turn + 1, score, action, probs))
        board, gained, _ = move(board, action)
        score += gained
        turn += 1
        board = spawn(board, rng)
        if args.step:
            input("[Enter] next move... ")
        elif args.speed > 0:
            time.sleep(args.speed)

    if not args.no_clear:
        print("\033[H\033[J", end="")
    print(render_frame(board, turn, score))
    if args.challenge20:
        print(f"\n20-TURN CHALLENGE RESULT: score {score}, max tile {max_tile(board)}")
    elif game_over(board):
        print(f"\nGAME OVER after {turn} turns: score {score}, max tile {max_tile(board)}")
    else:
        print(f"\nStopped after {turn} turns: score {score}, max tile {max_tile(board)}")


if __name__ == "__main__":
    main()
