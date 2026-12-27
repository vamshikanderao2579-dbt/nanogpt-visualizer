"""2048 game engine.

Board representation: a tuple of 16 ints, row-major. Each int is the
*exponent* of the tile: 0 = empty, 1 = 2, 2 = 4, 3 = 8, ..., 11 = 2048.
Exponents are also exactly the token ids the transformer student reads:
a board is a 16-token sequence, just like a sentence is a token sequence.

Actions: 0 = up, 1 = down, 2 = left, 3 = right.
"""
from __future__ import annotations

import random
from functools import lru_cache

UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_NAMES = ["up", "down", "left", "right"]
Board = tuple  # tuple[int, ...] of length 16


def empty_board() -> Board:
    return (0,) * 16


def tile_value(exp: int) -> int:
    return 0 if exp == 0 else 2 ** exp


def max_tile(board: Board) -> int:
    return tile_value(max(board))


def _slide_line(line: tuple) -> tuple:
    """Slide one line of 4 exponents toward index 0, merging each pair once.

    Returns (new_line, gained_score). Merge-once rule: [2,2,4,0] (values)
    becomes [4,4,0,0], never [8,0,0,0] — a tile created by a merge cannot
    merge again in the same move.
    """
    tiles = [e for e in line if e != 0]
    out, gained, i = [], 0, 0
    while i < len(tiles):
        if i + 1 < len(tiles) and tiles[i] == tiles[i + 1]:
            merged = tiles[i] + 1
            out.append(merged)
            gained += tile_value(merged)
            i += 2
        else:
            out.append(tiles[i])
            i += 1
    out.extend([0] * (4 - len(out)))
    return tuple(out), gained


# Cell indices for each of the 4 lines, ordered from the edge tiles move
# toward. Sliding "toward index 0 of the line" then handles every direction.
_LINES = {
    LEFT: [[r * 4 + c for c in range(4)] for r in range(4)],
    RIGHT: [[r * 4 + c for c in (3, 2, 1, 0)] for r in range(4)],
    UP: [[r * 4 + c for r in range(4)] for c in range(4)],
    DOWN: [[r * 4 + c for r in (3, 2, 1, 0)] for c in range(4)],
}


@lru_cache(maxsize=200_000)
def move(board: Board, action: int) -> tuple:
    """Apply a slide (no spawn). Returns (new_board, gained, moved)."""
    cells = list(board)
    gained = 0
    for idxs in _LINES[action]:
        line = tuple(board[i] for i in idxs)
        new_line, g = _slide_line(line)
        gained += g
        for i, v in zip(idxs, new_line):
            cells[i] = v
    new_board = tuple(cells)
    return new_board, gained, new_board != board


def legal_moves(board: Board) -> list:
    return [a for a in range(4) if move(board, a)[2]]


def spawn(board: Board, rng: random.Random) -> Board:
    """Place a random tile: 2 with p=0.9, 4 with p=0.1, uniform empty cell."""
    empties = [i for i, e in enumerate(board) if e == 0]
    if not empties:
        return board
    i = rng.choice(empties)
    exp = 1 if rng.random() < 0.9 else 2
    cells = list(board)
    cells[i] = exp
    return tuple(cells)


def new_game(rng: random.Random) -> Board:
    return spawn(spawn(empty_board(), rng), rng)


def game_over(board: Board) -> bool:
    if any(e == 0 for e in board):
        return False
    for r in range(4):
        for c in range(4):
            e = board[r * 4 + c]
            if c + 1 < 4 and board[r * 4 + c + 1] == e:
                return False
            if r + 1 < 4 and board[(r + 1) * 4 + c] == e:
                return False
    return True


def render(board: Board) -> str:
    rows = []
    for r in range(4):
        rows.append(" ".join(f"{tile_value(board[r*4+c]):5d}" for c in range(4)))
    return "\n".join(rows)
