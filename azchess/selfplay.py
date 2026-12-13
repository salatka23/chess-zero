"""Play independent games together so each search round shares one inference batch."""

from dataclasses import dataclass, field

import chess
import numpy as np

from .chess_state import Position
from .search import Evaluator, Node, search


@dataclass
class Sample:
    state: np.ndarray
    actions: np.ndarray
    policy: np.ndarray
    turn: chess.Color
    value: float = 0.0


@dataclass
class Game:
    position: Position = field(default_factory=Position)
    root: Node = field(default_factory=Node)
    samples: list[Sample] = field(default_factory=list)
    result: str = "*"
    reason: str = ""

    def play(self, root: Node, rng: np.random.Generator, sample_plies: int, max_plies: int) -> None:
        policy = root.distribution()
        pos = self.position
        state = pos.pack() if root.tree is None else root.tree.observation()
        self.samples.append(Sample(state, root.actions, policy.astype(np.float32), pos.board.turn))
        if len(self.samples) <= sample_plies:
            edge = int(rng.choice(len(policy), p=policy))
        else:
            edge = int(rng.choice(np.flatnonzero(root.visits == root.visits.max())))
        # Retain the selected subtree and discard its siblings.
        self.root = root.advance(edge)
        if self.root.tree is None:
            pos.push(root.moves[edge])
        else:
            # Only visited children can be selected. Search already classified
            # them, so python-chess only needs to adjudicate an ending.
            frame, terminal = self.root.tree.played_frame()
            pos.push(root.moves[edge], frame=frame)
            if not terminal and len(self.samples) < max_plies:
                return
        outcome = pos.outcome()
        if outcome is None and len(self.samples) < max_plies:
            return
        self.result = outcome.result() if outcome else "1/2-1/2"
        self.reason = outcome.termination.name.lower() if outcome else "ply_limit"
        if outcome and outcome.winner is not None:
            for sample in self.samples:
                sample.value = 1.0 if sample.turn == outcome.winner else -1.0
        self.root = Node()

    def record(self) -> dict:
        return {
            "result": self.result,
            "reason": self.reason,
            "moves": [m.uci() for m in self.position.board.move_stack],
        }


def self_play(
    evaluate: Evaluator,
    rng: np.random.Generator,
    games: int,
    simulations: int,
    max_plies: int,
    sample_plies: int,
    backend: str = "python",
) -> list[Game]:
    batch = [Game() for _ in range(games)]
    active = batch
    while active:
        roots = search(
            [g.position for g in active],
            evaluate,
            simulations,
            roots=[g.root for g in active],
            rng=rng,
            backend=backend,
        )
        for game, root in zip(active, roots):
            game.play(root, rng, sample_plies, max_plies)
        active = [g for g in active if g.result == "*"]
    return batch
