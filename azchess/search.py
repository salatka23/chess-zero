"""PUCT search with one pending leaf per game and optional double buffering."""

from dataclasses import dataclass, field
from importlib.util import find_spec
from time import perf_counter
from typing import Protocol

import chess
import numpy as np
import torch

from .chess_state import Position, action_index, unpack
from .graphs import ForwardGraphs, QueuedGraphs, legal_logits
from .network import ChessNet

# On the 5080, splitting smaller batches costs more than the CPU work it hides.
MIN_OVERLAP_GAMES = 192


def resolve_backend(name: str) -> str:
    if name == "python":
        return name
    if name not in ("auto", "cpp"):
        raise ValueError(f"Unknown search backend {name}")
    if find_spec("azchess._native") is not None:
        return "cpp"
    if name == "cpp":
        raise RuntimeError(
            "C++ search is unavailable. Run python build_native.py in the project directory."
        )
    return "python"


def pad_actions(rows: list[np.ndarray]) -> np.ndarray:
    padded = np.full((len(rows), max(map(len, rows))), -1, dtype=np.int16)
    for i, row in enumerate(rows):
        padded[i, : len(row)] = row
    return padded


class Evaluator(Protocol):
    def __call__(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return padded legal priors and side-to-move values."""
        ...


class NetworkEvaluator:
    def __init__(self, model: ChessNet, *, cuda_graphs: bool = False, overlap: bool = False):
        self.device = next(model.parameters()).device
        if overlap and not cuda_graphs:
            raise ValueError("Overlapping search requires --cuda-graphs")
        self.model = model.eval()
        self.overlap = overlap
        graphs = QueuedGraphs if overlap else ForwardGraphs
        self.graphs = graphs(self.model) if cuda_graphs else None
        self.calls = 0
        self.second_lane_calls = 0
        self.positions = 0
        self.elapsed_s = 0.0

    @torch.inference_mode()
    def submit(self, states, actions, lane):
        start = perf_counter()
        self.calls += 1
        self.second_lane_calls += int(lane == 1)
        self.positions += len(states)
        collect = self.graphs.submit(states, actions, lane)
        self.elapsed_s += perf_counter() - start

        def finish():
            # Only charge exposed wait time. The interval spent in C++ on the
            # other lane is already counted in self-play.
            start = perf_counter()
            result = collect()
            self.elapsed_s += perf_counter() - start
            return result

        return finish

    @torch.inference_mode()
    def __call__(self, states: np.ndarray, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.overlap:
            return self.submit(states, actions, 0)()
        start = perf_counter()
        self.calls += 1
        self.positions += len(states)
        # Queue both inputs before inference. A blocking transfer of the action
        # indices after the forward pass forced a second CPU wait every round.
        indices = torch.from_numpy(actions).to(self.device, non_blocking=True).long()
        if self.graphs is None:
            x = torch.from_numpy(unpack(states)).to(self.device)
            logits, values = self.model(x)
        else:
            logits, values = self.graphs(states)
        policy = legal_logits(logits, indices).softmax(dim=1)
        result = torch.cat((policy, values[:, None]), dim=1).cpu().numpy()
        if not np.isfinite(result).all():
            raise FloatingPointError("Non-finite network output")
        self.elapsed_s += perf_counter() - start
        return result[:, :-1], result[:, -1]


@dataclass(slots=True)
class Node:
    # Edge values and visits are always from this node's player's perspective.
    moves: list[chess.Move] = field(default_factory=list)
    actions: np.ndarray | None = None
    prior: np.ndarray | None = None
    visits: np.ndarray | None = None
    total: np.ndarray | None = None
    children: dict[int, "Node"] = field(default_factory=dict)
    terminal: float | None = None
    tree: object | None = field(default=None, repr=False)

    def advance(self, edge: int) -> "Node":
        """Promote one visited child. Native trees keep their descendants in C++."""
        if self.tree is None:
            return self.children[edge]
        self.tree.advance(edge)
        return Node(tree=self.tree)

    def select(self, cpuct: float) -> int:
        scale = cpuct * np.sqrt(1 + self.visits.sum())
        q = self.total / np.maximum(self.visits, 1)
        return int(np.argmax(q + scale * self.prior / (1 + self.visits)))

    def distribution(self) -> np.ndarray:
        return self.visits / self.visits.sum()


def native_tree(pos: Position):
    from . import _native

    initial = pos.board.root()
    if initial.chess960 or not initial.is_valid():
        raise ValueError("C++ search requires a valid standard chess position")
    return _native.Tree(
        pos.frames[0][:12].tolist(),
        initial.clean_castling_rights(),
        initial.ep_square if initial.has_legal_en_passant() else -1,
        initial.ply(),
        initial.halfmove_clock,
        [(m.from_square, m.to_square, m.promotion or 0) for m in pos.board.move_stack],
    )


def _native_search(positions, roots, evaluate, simulations, rng, cpuct):
    from . import _native

    for pos, root in zip(positions, roots, strict=True):
        if root.tree is None:
            root.tree = native_tree(pos)

    def noise(size):
        return rng.dirichlet(np.full(size, 0.3))

    args = (
        [root.tree for root in roots],
        evaluate,
        simulations,
        noise if rng is not None else None,
        cpuct,
    )
    if getattr(evaluate, "overlap", False) and len(roots) >= MIN_OVERLAP_GAMES:
        try:
            _native.search(*args, evaluate.submit)
        except BaseException:
            # A failure in one lane may leave copies into the other lane's
            # pinned memory in flight. Drain them before reusing the evaluator.
            if isinstance(evaluate, NetworkEvaluator):
                evaluate.graphs.drain()
            raise
    else:
        _native.search(*args)
    for root in roots:
        moves, root.actions, root.prior, root.visits, root.total = root.tree.snapshot()
        root.moves = [chess.Move(src, dst, promo or None) for src, dst, promo in moves]
    return roots


def _expand(positions: list[Position], nodes: list[Node], evaluate: Evaluator) -> list[float]:
    states, pending = [], []
    values = [0.0] * len(nodes)
    for i, (pos, node) in enumerate(zip(positions, nodes, strict=True)):
        if node.terminal is None:
            outcome = pos.outcome()
            if outcome is not None:
                node.terminal = (
                    0.0
                    if outcome.winner is None
                    else (1.0 if outcome.winner == pos.board.turn else -1.0)
                )
        if node.terminal is not None:
            values[i] = node.terminal
            continue
        node.moves = list(pos.board.legal_moves)
        node.actions = np.array([action_index(m, pos.board.turn) for m in node.moves], dtype=np.int16)
        states.append(pos.pack())
        pending.append(i)

    if pending:
        actions = pad_actions([nodes[i].actions for i in pending])
        priors, estimates = evaluate(np.stack(states), actions)
        for i, prior, value in zip(pending, priors, estimates, strict=True):
            node = nodes[i]
            node.prior = prior[: len(node.moves)].copy()
            node.visits = np.zeros(len(node.moves), dtype=np.int32)
            node.total = np.zeros(len(node.moves), dtype=np.float64)
            values[i] = float(value)
    return values


def search(
    positions: list[Position],
    evaluate: Evaluator,
    simulations: int,
    *,
    roots: list[Node] | None = None,
    rng: np.random.Generator | None = None,
    cpuct: float = 1.5,
    backend: str = "python",
) -> list[Node]:
    """Run additional simulations on nonterminal roots. Only self-play passes an RNG."""
    if simulations < 1 or not positions:
        raise ValueError("Search needs nonterminal positions and at least one simulation")
    if roots is None:
        roots = [Node() for _ in positions]
    if resolve_backend(backend) == "cpp":
        return _native_search(positions, roots, evaluate, simulations, rng, cpuct)
    fresh = [(p, n) for p, n in zip(positions, roots, strict=True) if n.prior is None]
    if fresh:
        _expand([p for p, _ in fresh], [n for _, n in fresh], evaluate)
    for root in roots:
        if root.terminal is not None:
            raise ValueError("Cannot search a terminal position")
        if rng is not None:
            noise = rng.dirichlet(np.full(len(root.moves), 0.3))
            root.prior = 0.75 * root.prior + 0.25 * noise

    for _ in range(simulations):
        paths = [[] for _ in positions]
        leaves = []
        try:
            for pos, node, path in zip(positions, roots, paths):
                while node.prior is not None:
                    edge = node.select(cpuct)
                    pos.push(node.moves[edge])
                    path.append((node, edge))
                    if edge not in node.children:
                        node.children[edge] = Node()
                    node = node.children[edge]
                leaves.append(node)
            values = _expand(positions, leaves, evaluate)
        finally:
            for pos, path in zip(positions, paths):
                for _edge in path:
                    pos.pop()

        for path, value in zip(paths, values):
            for node, edge in reversed(path):
                value = -value
                node.visits[edge] += 1
                node.total[edge] += value
    return roots
