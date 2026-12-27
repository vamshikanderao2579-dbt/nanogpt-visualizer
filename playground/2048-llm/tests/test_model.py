import random

import torch

from game2048.engine import LEFT, legal_moves, move, new_game
from game2048.model import StudentTransformer, augment, predict_probs
from game2048.teacher import best_move, heuristic_move


def test_forward_shape():
    model = StudentTransformer()
    x = torch.randint(0, 12, (5, 16))
    assert model(x).shape == (5, 4)


def test_probs_mask_illegal():
    model = StudentTransformer()
    # Full distinct top row: only DOWN is legal.
    board = (1, 2, 3, 4) + (0,) * 12
    probs = predict_probs(model, board)
    assert abs(sum(probs) - 1.0) < 1e-5
    legal = legal_moves(board)
    for a in range(4):
        if a not in legal:
            assert probs[a] == 0.0


def test_symmetry_augmentation_preserves_legality_and_score():
    rng = random.Random(3)
    board = new_game(rng)
    # Play a few teacher moves to get an interesting board.
    from game2048.engine import spawn
    for _ in range(30):
        a = heuristic_move(board)
        board, _, _ = move(board, a)
        board = spawn(board, rng)
    action = heuristic_move(board)
    _, gained, moved = move(board, action)
    assert moved
    pairs = augment(board, action)
    assert len(pairs) == 8
    for b_aug, a_aug in pairs:
        _, gained_aug, moved_aug = move(b_aug, a_aug)
        assert moved_aug
        assert gained_aug == gained
        assert sorted(b_aug) == sorted(board)


def test_teacher_picks_legal_move():
    rng = random.Random(5)
    board = new_game(rng)
    assert best_move(board, depth=2) in legal_moves(board)
    assert heuristic_move(board) in legal_moves(board)


def test_watch_frame_renders():
    from game2048.watch import render_frame
    board = new_game(random.Random(0))
    frame = render_frame(board, turn=1, score=0, action=LEFT,
                         probs=[0.1, 0.2, 0.6, 0.1])
    assert "Turn 1" in frame and "left" in frame
