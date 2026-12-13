import chess
import numpy as np
import pytest

from azchess.chess_state import ACTIONS, Position, action_index, unpack


def test_current_player_orientation_and_history():
    pos = Position()
    initial = pos.pack()
    pos.push(chess.Move.from_uci("e2e4"))
    white, black = unpack(np.stack([initial, pos.pack()]))
    assert white.shape == (119, 8, 8)
    assert white.dtype == np.float32
    assert white[:12].sum() == 32
    assert not white[14:112].any()
    assert black[0, 1, :].all() and black[5, 0, 4]
    assert black[6, 4, 4] and not black[6, 6, 4]
    assert black[14 + 6, 6, 4] and not black[14 + 6, 4, 4]
    assert white[112].all() and not black[112].any()
    assert black[113, 0, 0] == 1 / 512
    assert black[114:118].all()
    np.testing.assert_array_equal(pos.pack(), Position(pos.board).pack())
    pos.pop()
    np.testing.assert_array_equal(initial, pos.pack())


@pytest.mark.parametrize(
    "fen",
    [
        chess.STARTING_FEN,
        "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
        "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 10",
        "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
    ],
)
def test_legal_actions_are_unique_and_color_symmetric(fen):
    board = chess.Board(fen)
    assert board.is_valid()
    for pos in (board, board.mirror()):
        indices = [action_index(move, pos.turn) for move in pos.legal_moves]
        assert len(indices) == len(set(indices))
        assert min(indices) >= 0 and max(indices) < ACTIONS
    for move in board.legal_moves:
        mirror = chess.Move(move.from_square ^ 56, move.to_square ^ 56, promotion=move.promotion)
        assert mirror in board.mirror().legal_moves
        assert action_index(move, board.turn) == action_index(mirror, not board.turn)


def test_special_moves():
    def plane(uci):
        return action_index(chess.Move.from_uci(uci), chess.WHITE) // 64

    assert plane("e1g1") == 15
    assert plane("e5d6") == 49
    assert plane("a7a8q") == 0
    assert plane("g1f3") in range(56, 64)
    assert {plane(f"b7{file}8{p}") for p in "nbr" for file in "abc"} == set(range(64, 73))


def test_occurrence_and_fifty_move_draws():
    pos = Position()
    for repetition in (2, 3):
        for move in ("g1f3", "g8f6", "f3g1", "f6g8"):
            pos.push(chess.Move.from_uci(move))
        planes = unpack(pos.pack()[None])[0]
        assert planes[12].all()
        assert planes[13].all() == (repetition == 3)
        if repetition == 2:
            assert pos.outcome() is None
    assert pos.outcome().termination == chess.Termination.THREEFOLD_REPETITION
    pos.pop()
    assert pos.outcome() is None
    pos = Position(chess.Board("4k3/8/8/8/8/8/1R6/4K3 w - - 100 70"))
    assert pos.outcome().termination == chess.Termination.FIFTY_MOVES
    mate = Position(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 100 70"))
    assert mate.outcome().winner == chess.WHITE
