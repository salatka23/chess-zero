import chess
import numpy as np
import pytest

from azchess.chess_state import Position, action_index
from azchess.match import match
from azchess.search import search
from azchess.selfplay import self_play


def uniform(states, actions):
    mask = actions >= 0
    return mask / mask.sum(1, keepdims=True), np.zeros(len(states))


def test_search_batches_games_and_restores_positions():
    a, b = Position(), Position()
    b.push(chess.Move.from_uci("e2e4"))
    before = [p.pack() for p in (a, b)]
    batches = []

    def evaluate(states, actions):
        batches.append(len(states))
        return uniform(states, actions)

    roots = search([a, b], evaluate, 32)
    assert batches == [2] * 33
    for root, initial, pos in zip(roots, before, (a, b)):
        assert root.visits.sum() == 32
        assert root.distribution().sum() == pytest.approx(1.0)
        np.testing.assert_array_equal(pos.pack(), initial)
    edge = roots[0].visits.argmax()
    child = roots[0].children[edge]
    previous = child.visits.sum()
    a.push(roots[0].moves[edge])
    search([a], uniform, 4, roots=[child])
    assert child.visits.sum() == previous + 4


def test_terminal_leaf_is_never_evaluated_and_sign_is_flipped():
    pos = Position(chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1"))
    index = action_index(chess.Move.from_uci("g6g7"), chess.WHITE)
    calls = []

    def force_mate(states, actions):
        calls.append(len(states))
        return (actions == index).astype(float), np.zeros(len(states))

    (root,) = search([pos], force_mate, 5)
    best = int(root.visits.argmax())
    assert root.moves[best].uci() == "g6g7"
    assert root.total[best] == 5
    assert calls == [1]
    assert pos.board.is_valid()


def test_two_ply_backup_and_exception_rollback():
    pos = Position()
    before = pos.pack()

    def force_first(states, actions):
        priors = np.zeros_like(actions, dtype=float)
        priors[:, 0] = 1
        return priors, np.full(len(states), 0.25)

    (root,) = search([pos], force_first, 2)
    assert root.total[0] == 0
    assert root.children[0].total[0] == -0.25

    def fail(states, actions):
        raise RuntimeError("evaluation interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        search([pos], fail, 1, roots=[root])
    np.testing.assert_array_equal(pos.pack(), before)
    assert not pos.board.move_stack


def test_fools_mate_targets_and_limit_draws():
    script = ["f2f3", "e7e5", "g2g4", "d8h4"]

    def scripted(states, actions):
        ply = int(states[0, -6])
        target = action_index(chess.Move.from_uci(script[min(3, ply)]), ply % 2 == 0)
        return (actions == target).astype(float), np.zeros(len(states))

    (game,) = self_play(scripted, np.random.default_rng(42), 1, 1, 4, 0)
    assert game.record() == {"result": "0-1", "reason": "checkmate", "moves": script}
    assert [s.value for s in game.samples] == [-1, 1, -1, 1]
    (drawn,) = self_play(uniform, np.random.default_rng(42), 1, 2, 5, 2)
    assert drawn.reason == "ply_limit"
    assert all(s.value == 0 for s in drawn.samples)


def test_paired_match_swaps_colors_and_preserves_openings():
    result = match(uniform, uniform, pairs=3, simulations=1, max_plies=4, seed=42)
    assert result["score_fraction"] == 0.5
    games = result["games"]
    assert len(games) == 6
    for a, b in zip(games[:3], games[3:]):
        assert a["candidate_color"] == "white" and b["candidate_color"] == "black"
        assert a["moves"] == b["moves"]
        assert a["score"] + b["score"] == 1
