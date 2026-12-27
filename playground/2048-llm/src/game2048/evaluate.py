"""Evaluation: full games + the 20-turn challenge, seeded and comparable.

Every policy plays the same seeds, so numbers are comparable across
training rounds. The 20-turn challenge asks: how much score / how big a
tile can you build in your first 20 moves? Short horizon, less luck,
great for watching the student improve round over round.
"""
from __future__ import annotations

import argparse
import random
import statistics
from collections import Counter

from .engine import game_over, max_tile, move, new_game, spawn
from .teacher import best_move, heuristic_move, random_move

CHALLENGE_TURNS = 20


def play_game(policy, seed: int, max_turns: int | None = None) -> dict:
    """policy(board, rng) -> action. Returns score/max_tile/moves and the
    20-turn challenge snapshot (score and max tile after 20 moves)."""
    rng = random.Random(seed)
    board = new_game(rng)
    score = moves = 0
    challenge = None
    while not game_over(board):
        if max_turns is not None and moves >= max_turns:
            break
        action = policy(board, rng)
        board, gained, moved = move(board, action)
        if not moved:
            raise ValueError(f"policy chose illegal move {action}")
        score += gained
        moves += 1
        board = spawn(board, rng)
        if moves == CHALLENGE_TURNS:
            challenge = {"score": score, "max_tile": max_tile(board)}
    if challenge is None:  # game ended before turn 20
        challenge = {"score": score, "max_tile": max_tile(board)}
    return {"score": score, "max_tile": max_tile(board), "moves": moves,
            "challenge20": challenge}


def evaluate_policy(policy, games: int = 30, seed0: int = 10_000) -> dict:
    results = [play_game(policy, seed0 + i) for i in range(games)]
    return {
        "games": games,
        "avg_score": statistics.mean(r["score"] for r in results),
        "median_score": statistics.median(r["score"] for r in results),
        "avg_moves": statistics.mean(r["moves"] for r in results),
        "max_tile_dist": dict(sorted(Counter(r["max_tile"] for r in results).items())),
        "best_max_tile": max(r["max_tile"] for r in results),
        "challenge20_avg_score": statistics.mean(
            r["challenge20"]["score"] for r in results),
        "challenge20_avg_max_tile": statistics.mean(
            r["challenge20"]["max_tile"] for r in results),
        "challenge20_best_max_tile": max(
            r["challenge20"]["max_tile"] for r in results),
    }


def format_eval(name: str, ev: dict) -> str:
    dist = ", ".join(f"{tile}x{n}" for tile, n in ev["max_tile_dist"].items())
    return (
        f"{name:<14} avg score {ev['avg_score']:>9.0f}  "
        f"median {ev['median_score']:>7.0f}  avg moves {ev['avg_moves']:>6.0f}  "
        f"max tiles [{dist}]  |  20-turn: avg score "
        f"{ev['challenge20_avg_score']:.0f}, avg max tile "
        f"{ev['challenge20_avg_max_tile']:.0f}, best {ev['challenge20_best_max_tile']}"
    )


def load_student(checkpoint: str):
    import torch
    from .model import StudentTransformer, student_move

    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = StudentTransformer(**ckpt["config"])
    model.load_state_dict(ckpt["model"])
    model.eval()
    return model, (lambda board, rng: student_move(model, board)), ckpt


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate 2048 policies")
    ap.add_argument("--checkpoint", default="checkpoint.pt")
    ap.add_argument("--games", type=int, default=30)
    ap.add_argument("--teacher-games", type=int, default=10,
                    help="expectimax is slow; fewer games for the teacher")
    ap.add_argument("--depth", type=int, default=2)
    ap.add_argument("--seed0", type=int, default=10_000)
    args = ap.parse_args()

    print(f"Evaluating over seeded games (seed0={args.seed0})...")
    print(format_eval("random", evaluate_policy(
        lambda b, r: random_move(b, r), args.games, args.seed0)))
    print(format_eval("heuristic", evaluate_policy(
        lambda b, r: heuristic_move(b), args.games, args.seed0)))
    try:
        _, student_policy, ckpt = load_student(args.checkpoint)
        print(f"(student checkpoint: round {ckpt.get('round', '?')}, "
              f"trained on {ckpt.get('total_teacher_games', '?')} teacher games)")
        print(format_eval("student", evaluate_policy(
            student_policy, args.games, args.seed0)))
    except FileNotFoundError:
        print(f"student: no checkpoint at {args.checkpoint} — train first")
    print(format_eval("teacher", evaluate_policy(
        lambda b, r: best_move(b, args.depth), args.teacher_games, args.seed0)))


if __name__ == "__main__":
    main()
