from threading import Event

import chess
import numpy as np
import pytest

from azchess import player
from azchess.chess_state import Position


def test_timed_play_reuses_tree_and_preserves_history(monkeypatch):
    board = chess.Board()
    board.push_san("e4")
    before = board.fen()
    now = [0.0]
    calls = []
    updates = []
    monkeypatch.setattr(player, "perf_counter", lambda: now[0])

    def evaluate(states, actions):
        now[0] += 0.01
        calls.append(states.copy())
        legal = actions >= 0
        return legal / legal.sum(1, keepdims=True), np.zeros(len(states))

    result = player.think(board, evaluate, "python", 0.25, Event(), updates.append)
    assert 0.25 <= result.elapsed < 0.28
    assert result.move in board.legal_moves and board.fen() == before
    assert 0 < updates[0].simulations < result.simulations
    assert len(calls) == result.simulations + 1
    np.testing.assert_array_equal(calls[0][0], Position(board).pack())


def test_stop_search_and_refuse_terminal_board():
    cancel = Event()

    def cancel_after_evaluation(states, actions):
        cancel.set()
        return np.full_like(actions, 1 / actions.shape[1], dtype=float), np.zeros(len(states))

    assert player.think(chess.Board(), cancel_after_evaluation, "python", 5, cancel, print) is None
    with pytest.raises(ValueError, match="ended"):
        player.think(chess.Board("7k/6Q1/6K1/8/8/8/8/8 b - - 0 1"), None, "python", 5, Event(), print)
