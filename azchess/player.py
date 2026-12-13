"""Timed, noise-free play using the same PUCT search as training."""

from collections.abc import Callable
from dataclasses import dataclass
from threading import Event
from time import perf_counter

import chess

from .chess_state import Position
from .search import Evaluator, search


@dataclass(frozen=True)
class Analysis:
    move: chess.Move
    simulations: int
    elapsed: float


def think(
    board: chess.Board,
    evaluate: Evaluator,
    backend: str,
    seconds: float,
    cancel: Event,
    report: Callable[[Analysis], None],
) -> Analysis | None:
    """Reuse the tree across short chunks so cancellation and the time limit respond quickly."""
    pos = Position(board)
    if pos.outcome() is not None:
        raise ValueError("The game has ended")
    roots = None
    start = perf_counter()
    last_report = start
    chunk = 1
    while not cancel.is_set():
        before = perf_counter()
        roots = search([pos], evaluate, chunk, roots=roots, backend=backend)
        now = perf_counter()
        if cancel.is_set():
            return None
        remaining = seconds - (now - start)
        if remaining <= 0 or now - last_report >= 0.1:
            root = roots[0]
            info = Analysis(root.moves[int(root.visits.argmax())], int(root.visits.sum()), now - start)
            if remaining <= 0:
                return info
            report(info)
            last_report = now
        # Target about 25 ms per chunk, tapering to a single simulation at the deadline.
        per_sim = max(1e-7, (now - before) / chunk)
        chunk = max(1, min(256, int(min(0.025, remaining * 0.8) / per_sim)))
    return None
