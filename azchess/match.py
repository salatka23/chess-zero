"""Compare two evaluators at equal search budgets, alternating colors."""

import chess
import numpy as np

from .chess_state import Position
from .search import Evaluator, search


def _opening(rng: np.random.Generator) -> chess.Board:
    while True:
        board = chess.Board()
        for _ in range(4):
            moves = list(board.legal_moves)
            board.push(moves[rng.integers(len(moves))])
        if not board.is_game_over():
            return board


def match(
    candidate: Evaluator,
    opponent: Evaluator,
    pairs: int,
    simulations: int,
    max_plies: int,
    seed: int,
    backend: str = "python",
) -> dict:
    rng = np.random.default_rng(seed)
    openings = [_opening(rng) for _ in range(pairs)]
    results = []
    for candidate_color in (chess.WHITE, chess.BLACK):
        active = [Position(board) for board in openings]
        for ply in range(max_plies):
            evaluator = candidate if active[0].board.turn == candidate_color else opponent
            # Start a new tree on every turn. No evaluator sees the other's priors or visits.
            roots = search(active, evaluator, simulations, backend=backend)
            unfinished = []
            for pos, root in zip(active, roots):
                pos.push(root.moves[int(root.visits.argmax())])
                outcome = pos.outcome()
                if outcome is None and ply + 1 < max_plies:
                    unfinished.append(pos)
                    continue
                score = (
                    0.5
                    if outcome is None or outcome.winner is None
                    else float(outcome.winner == candidate_color)
                )
                results.append(
                    {
                        "candidate_color": chess.COLOR_NAMES[candidate_color],
                        "score": score,
                        "moves": [m.uci() for m in pos.board.move_stack],
                        "reason": outcome.termination.name.lower() if outcome else "ply_limit",
                    }
                )
            active = unfinished
            if not active:
                break
    scores = [r["score"] for r in results]
    return {
        "wins": scores.count(1),
        "draws": scores.count(0.5),
        "losses": scores.count(0),
        "score_fraction": sum(scores) / len(scores),
        "seed": seed,
        "simulations": simulations,
        "ply_limit_draws": sum(r["reason"] == "ply_limit" for r in results),
        "games": results,
    }
