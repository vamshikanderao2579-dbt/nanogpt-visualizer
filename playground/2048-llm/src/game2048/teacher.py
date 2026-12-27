"""Teacher player: expectimax search over a hand-written heuristic.

Expectimax = minimax where the opponent is randomness. Player nodes take
the max over moves; chance nodes take the expected value over every
possible tile spawn (each empty cell x {2: 0.9, 4: 0.1}).

Depth is counted in player moves. Depth 2 plays respectably and, with
line-score caching, is fast enough to generate training trajectories on
a laptop CPU. Chance nodes with many empty cells are approximated
(leaf-averaged) to keep it fast — early-game boards are forgiving anyway.
"""
from __future__ import annotations

import random
from functools import lru_cache

from .engine import Board, legal_moves, move

# Heuristic weights. These encode the folk wisdom of 2048:
# keep empty cells, keep big tiles in a corner, keep rows monotonic,
# keep neighbours similar (smooth), keep mergeable pairs available.
W_EMPTY = 350.0
W_MERGE_PAIR = 180.0
W_SMOOTH = -45.0
W_MONO = -90.0
W_CORNER = 600.0
W_MAX = 60.0

_CORNERS = (0, 3, 12, 15)


@lru_cache(maxsize=65536)
def _line_score(line: tuple) -> float:
    """Score one row/column: merge pairs, smoothness, monotonicity."""
    merge_pairs = 0
    smooth = 0
    for i in range(3):
        a, b = line[i], line[i + 1]
        if a != 0 and b != 0:
            smooth += abs(a - b)
            if a == b:
                merge_pairs += 1
    dec = sum(max(0, line[i + 1] - line[i]) for i in range(3))
    inc = sum(max(0, line[i] - line[i + 1]) for i in range(3))
    mono = min(dec, inc)
    return W_MERGE_PAIR * merge_pairs + W_SMOOTH * smooth + W_MONO * mono


@lru_cache(maxsize=200_000)
def heuristic(board: Board) -> float:
    empty = board.count(0)
    max_exp = max(board)
    score = W_EMPTY * empty + W_MAX * max_exp * max_exp
    if any(board[i] == max_exp for i in _CORNERS):
        score += W_CORNER
    for r in range(4):
        score += _line_score(board[r * 4:r * 4 + 4])
    for c in range(4):
        score += _line_score((board[c], board[4 + c], board[8 + c], board[12 + c]))
    return score


def _chance_value(board: Board, depth: int) -> float:
    """Expected value after a random spawn, then `depth` more player moves."""
    empties = [i for i, e in enumerate(board) if e == 0]
    if not empties:
        return _player_value(board, depth)
    if depth == 0 or len(empties) > 7:
        # Leaf average over spawns. Also used as approximation when the
        # board is wide open: exact expansion explodes, early boards forgive.
        cells = list(board)
        total = 0.0
        for i in empties:
            cells[i] = 1
            total += 0.9 * heuristic(tuple(cells))
            cells[i] = 2
            total += 0.1 * heuristic(tuple(cells))
            cells[i] = 0
        return total / len(empties)
    cells = list(board)
    total = 0.0
    for i in empties:
        for exp, p in ((1, 0.9), (2, 0.1)):
            cells[i] = exp
            total += p * _player_value(tuple(cells), depth)
        cells[i] = 0
    return total / len(empties)


def _player_value(board: Board, depth: int) -> float:
    if depth == 0:
        return heuristic(board)
    best = None
    for a in range(4):
        new_board, gained, moved = move(board, a)
        if not moved:
            continue
        v = gained + _chance_value(new_board, depth - 1)
        if best is None or v > best:
            best = v
    if best is None:  # no legal moves: dead board
        return heuristic(board) - 100_000.0
    return best


def best_move(board: Board, depth: int = 2) -> int:
    """Expectimax choice. depth=1 is greedy heuristic play."""
    best_action, best_value = None, None
    for a in range(4):
        new_board, gained, moved = move(board, a)
        if not moved:
            continue
        v = gained + _chance_value(new_board, depth - 1)
        if best_value is None or v > best_value:
            best_action, best_value = a, v
    if best_action is None:
        raise ValueError("no legal moves (game over)")
    return best_action


def heuristic_move(board: Board) -> int:
    """1-ply greedy baseline: maximize heuristic + immediate score."""
    return best_move(board, depth=1)


def random_move(board: Board, rng: random.Random) -> int:
    return rng.choice(legal_moves(board))
