import random

from game2048.engine import (DOWN, LEFT, RIGHT, UP, game_over, legal_moves,
                             max_tile, move, new_game, spawn)


def board_from_rows(rows):
    """rows of tile VALUES -> exponent board."""
    import math
    return tuple(0 if v == 0 else int(math.log2(v)) for row in rows for v in row)


def rows_of(board):
    return [[0 if board[r * 4 + c] == 0 else 2 ** board[r * 4 + c]
             for c in range(4)] for r in range(4)]


def test_slide_left_merges_once():
    b = board_from_rows([[2, 2, 4, 0]] + [[0] * 4] * 3)
    new, gained, moved = move(b, LEFT)
    assert rows_of(new)[0] == [4, 4, 0, 0]  # NOT [8,0,0,0]
    assert gained == 4 and moved


def test_double_merge():
    b = board_from_rows([[2, 2, 2, 2]] + [[0] * 4] * 3)
    new, gained, _ = move(b, LEFT)
    assert rows_of(new)[0] == [4, 4, 0, 0]
    assert gained == 8


def test_merge_after_gap():
    b = board_from_rows([[2, 0, 2, 4]] + [[0] * 4] * 3)
    new, gained, _ = move(b, LEFT)
    assert rows_of(new)[0] == [4, 4, 0, 0]
    assert gained == 4


def test_no_merge_for_different():
    b = board_from_rows([[2, 4, 8, 16]] + [[0] * 4] * 3)
    new, gained, moved = move(b, LEFT)
    assert rows_of(new)[0] == [2, 4, 8, 16]
    assert gained == 0 and not moved


def test_slide_right():
    b = board_from_rows([[2, 2, 4, 0]] + [[0] * 4] * 3)
    new, gained, _ = move(b, RIGHT)
    assert rows_of(new)[0] == [0, 0, 4, 4]
    assert gained == 4


def test_slide_up_down():
    b = board_from_rows([[2, 0, 0, 0], [2, 0, 0, 0], [4, 0, 0, 0], [0, 0, 0, 0]])
    new, gained, _ = move(b, UP)
    assert [rows_of(new)[r][0] for r in range(4)] == [4, 4, 0, 0]
    assert gained == 4
    new, gained, _ = move(b, DOWN)
    assert [rows_of(new)[r][0] for r in range(4)] == [0, 0, 4, 4]
    assert gained == 4


def test_legal_moves():
    b = board_from_rows([[2, 4, 8, 16]] + [[0] * 4] * 3)
    assert set(legal_moves(b)) == {DOWN}  # only down changes anything... 
    # left/right/up are no-ops for a full distinct top row


def test_game_over():
    full = board_from_rows([[2, 4, 2, 4], [4, 2, 4, 2], [2, 4, 2, 4], [4, 2, 4, 2]])
    assert game_over(full)
    mergeable = board_from_rows([[2, 2, 4, 8], [4, 8, 16, 32],
                                 [8, 16, 32, 64], [16, 32, 64, 128]])
    assert not game_over(mergeable)
    assert not game_over(new_game(random.Random(0)))


def test_spawn_adds_one_tile():
    rng = random.Random(1)
    b = new_game(rng)
    assert sum(1 for e in b if e != 0) == 2
    assert max_tile(b) in (2, 4)
    b2 = spawn(b, rng)
    assert sum(1 for e in b2 if e != 0) == 3
