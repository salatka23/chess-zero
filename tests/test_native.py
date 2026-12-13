"""Use the Python implementation as an independent oracle for search and rules."""

import random

import chess
import numpy as np
import pytest
import torch

from azchess.chess_state import Position, action_index
from azchess.network import ChessNet, ModelConfig, configure_device
from azchess.search import MIN_OVERLAP_GAMES, NetworkEvaluator, native_tree, search
from azchess.selfplay import self_play
from azchess.training import load_checkpoint, train

pytest.importorskip("azchess._native")

KIWIPETE = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"


@pytest.mark.parametrize(
    "fen,depth,nodes",
    [
        (chess.STARTING_FEN, 5, 4865609),
        (KIWIPETE, 4, 4085603),
        ("8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 4, 43238),
        ("r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 3, 9467),
    ],
)
def test_perft(fen, depth, nodes):
    assert native_tree(Position(chess.Board(fen))).perft(depth) == nodes


def evaluate(states, actions):
    # Unequal priors and both signs of value exercise PUCT arithmetic and backup.
    p = np.where(actions < 0, 0, (actions % 11) + 1).astype(np.float32)
    v = (states[:, -6] % 7).astype(np.float32) / 8 - 0.375
    return p / p.sum(1, keepdims=True), v


def compare_search(positions, simulations, noisy):
    batches = []

    def record(states, actions):
        batches.append((states.copy(), actions.copy()))
        return evaluate(states, actions)

    def check(states, actions):
        expected = batches.pop(0)
        np.testing.assert_array_equal(states, expected[0])
        np.testing.assert_array_equal(actions, expected[1])
        return evaluate(states, actions)

    def run(backend, evaluator):
        rng = np.random.default_rng(42) if noisy else None
        return search(positions, evaluator, simulations, backend=backend, rng=rng)

    baseline = run("python", record)
    native = run("cpp", check)
    assert not batches
    for a, b in zip(baseline, native, strict=True):
        assert a.moves == b.moves
        for field in ("actions", "visits", "total", "prior"):
            np.testing.assert_array_equal(getattr(a, field), getattr(b, field))


@pytest.mark.parametrize("noisy", [False, True])
def test_search_inputs_outputs_and_move_order(noisy):
    boards = [
        chess.Board(fen)
        for fen in (
            KIWIPETE,
            "r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1",
            "4k3/8/8/3pP3/8/8/8/4K3 w - d6 0 10",
            "4r1k1/8/8/3pP3/8/8/8/4K3 w - d6 0 10",  # EP exposes the king.
            "r1r1k3/1P6/8/8/8/8/8/4K3 w - - 0 1",
            "7k/8/5KQ1/8/8/8/8/8 w - - 99 70",
            "4k3/8/8/8/8/8/1n6/2B1K3 w - - 0 1",
        )
    ]
    boards += [board.mirror() for board in boards]
    repeated = chess.Board()
    for uci in ("g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1"):
        repeated.push_uci(uci)
    compare_search([Position(b) for b in [*boards, repeated]], 96, noisy)


def test_random_history_and_legal_moves():
    rng = random.Random(795)
    positions = []
    for _ in range(10):
        board = chess.Board()
        for ply in range(80):
            if board.outcome() or board.is_repetition(3):
                break
            if ply % 4 == 0:
                positions.append(Position(board))
            board.push(rng.choice(list(board.legal_moves)))
    compare_search(positions, 8, True)


@pytest.mark.parametrize(
    "fen",
    [
        "7k/6Q1/6K1/8/8/8/8/8 b - - 100 70",
        "7k/5Q2/6K1/8/8/8/8/8 b - - 0 1",
        "4k3/8/8/8/8/8/1R6/4K3 w - - 100 70",
        "4k3/8/8/8/8/8/1N6/4K3 w - - 0 1",
    ],
)
def test_terminal_root(fen):
    with pytest.raises(ValueError, match="terminal"):
        search([Position(chess.Board(fen))], evaluate, 1, backend="cpp")


def test_subtree_reuse_and_targets():
    def play(backend):
        return self_play(evaluate, np.random.default_rng(90), 3, 12, 72, 30, backend)

    for a, b in zip(play("python"), play("cpp"), strict=True):
        assert a.record() == b.record()
        np.testing.assert_array_equal(a.position.frames, b.position.frames)
        np.testing.assert_array_equal(a.position.pack(), b.position.pack())
        for x, y in zip(a.samples, b.samples, strict=True):
            for name in ("state", "actions", "policy", "value", "turn"):
                np.testing.assert_array_equal(getattr(x, name), getattr(y, name))


def test_overlap_orders_independent_groups_and_backs_up_terminal_leaves(monkeypatch):
    # Force the split on a small odd batch. The first lane has only terminal
    # leaves after its first move and never needs to submit a network request.
    monkeypatch.setattr("azchess.search.MIN_OVERLAP_GAMES", 2)
    mate = chess.Board("7k/8/5KQ1/8/8/8/8/8 w - - 0 1")
    target = action_index(chess.Move.from_uci("g6g7"), chess.WHITE)
    events = []

    class Delayed:
        overlap = True

        def __call__(self, states, actions):
            priors, values = evaluate(states, actions)
            for i, row in enumerate(actions):
                if target in row:
                    priors[i] = row == target
            return priors, values

        def submit(self, states, actions, lane):
            events.append(("submit", lane))

            def finish():
                events.append(("collect", lane))
                return self(states, actions)

            return finish

    for positions in ([Position() for _ in range(5)], [Position(mate), Position(mate), Position()]):
        callback = Delayed()
        expected = search(positions, callback.__call__, 8, backend="cpp")
        events.clear()
        actual = search(positions, callback, 8, backend="cpp")
        if len(positions) == 5:
            assert events[:4] == [("submit", 0), ("submit", 1), ("collect", 0), ("submit", 0)]
        else:
            assert events == [("submit", 1), ("collect", 1)] * 8
        for a, b in zip(expected, actual, strict=True):
            for attr in ("actions", "visits", "total", "prior"):
                np.testing.assert_array_equal(getattr(a, attr), getattr(b, attr))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlap_buffers_and_fp32_evaluation():
    model = ChessNet(ModelConfig(32, 2)).to(configure_device("cuda"))
    plain = NetworkEvaluator(model, cuda_graphs=True)
    pipeline = NetworkEvaluator(model, cuda_graphs=True, overlap=True)
    rng = np.random.default_rng(42)
    for n in (15, 16, 33, 47, 19, 55, 17, 15):
        requests = []
        for lane, width in enumerate((37, 19)):
            state = rng.integers(0, 2**64, (n, 119), dtype=np.uint64)
            state[:, -7:] = rng.integers(0, 2, (n, 7), dtype=np.uint64)
            actions = rng.integers(0, 4672, (n, width), dtype=np.int16)
            actions[0, -2:] = -1
            requests.append((state, actions))
        results = [pipeline.submit(*args, lane) for lane, args in enumerate(requests)]
        with pytest.raises(RuntimeError, match="idle"):
            pipeline.submit(*requests[0], 0)
        for lane in (1, 0):
            policy, values = results[lane]()
            expected, scores = plain(*requests[lane])
            np.testing.assert_allclose(policy, expected, atol=1e-6, rtol=1e-5)
            np.testing.assert_allclose(values, scores, atol=1e-6, rtol=1e-5)
            assert not policy[0, -2:].any()
        assert not pipeline.graphs.pending
        assert len(pipeline.graphs.cache) <= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlap_search_and_fallback():
    model = ChessNet(ModelConfig(16, 1)).to(configure_device("cuda"))
    ev = NetworkEvaluator(model, cuda_graphs=True, overlap=True)
    positions = [Position() for _ in range(MIN_OVERLAP_GAMES + 1)]
    search(positions[: MIN_OVERLAP_GAMES - 1], ev, 3, backend="cpp")
    assert ev.second_lane_calls == 0
    roots = search(positions, ev, 3, backend="cpp", rng=np.random.default_rng(17))
    assert ev.second_lane_calls == 3
    assert not ev.graphs.pending
    assert all(root.visits.sum() == 3 for root in roots)


@pytest.mark.parametrize(
    "script,reason",
    [
        (["f2f3", "e7e5", "g2g4", "d8h4"], "checkmate"),
        (["g1f3", "g8f6", "f3g1", "f6g8"] * 2, "threefold_repetition"),
    ],
)
def test_native_play_recognizes_terminal_child_before_ply_limit(script, reason):
    def scripted(states, actions):
        ply = min(int(states[0, -6]), len(script) - 1)
        action = action_index(chess.Move.from_uci(script[ply]), ply % 2 == 0)
        return (actions == action).astype(np.float32), np.zeros(len(states), dtype=np.float32)

    (game,) = self_play(scripted, np.random.default_rng(42), 1, 1, 20, 0, "cpp")
    assert game.reason == reason
    assert game.record()["moves"] == script
    reference = Position()
    for sample, move in zip(game.samples, script, strict=True):
        np.testing.assert_array_equal(sample.state, reference.pack())
        reference.push(chess.Move.from_uci(move))
    np.testing.assert_array_equal(game.position.frames, reference.frames)


def test_checkpoint_backend_switch(tmp_path):
    device = torch.device("cpu")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        seed = train(
            tmp_path / "seed",
            1,
            device,
            model_config=ModelConfig(8, 1),
            games=3,
            simulations=4,
            max_plies=12,
            steps=2,
            batch_size=8,
            backend="python",
        )
        a, b = [
            load_checkpoint(train(tmp_path / backend, 1, device, resume=seed, backend=backend))
            for backend in ("python", "cpp")
        ]
        assert a["numpy_rng"] == b["numpy_rng"]
        for section in ("weights", "replay"):
            for name in a[section]:
                assert torch.equal(a[section][name], b[section][name])
    finally:
        torch.set_num_threads(threads)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_graph_replay_changes_inputs_and_preserves_fp32():
    model = ChessNet(ModelConfig(32, 2)).to(configure_device("cuda"))
    plain = NetworkEvaluator(model)
    graphs = NetworkEvaluator(model, cuda_graphs=True)
    rng = np.random.default_rng(42)
    for n in (16, 1, 16, 7, 64, 32, 2, 4, 8, 24, 1):
        state = rng.integers(0, 2**64, (n, 119), dtype=np.uint64)
        state[:, -7:] = rng.integers(0, 2, (n, 7), dtype=np.uint64)
        state[:, -6] = 45
        state[:, -1] = 9  # FP32 division and reciprocal multiplication can differ.
        actions = rng.integers(0, 4672, (n, 34), dtype=np.int16)
        actions[0, -2:] = -1
        for expected, actual in zip(plain(state, actions), graphs(state, actions), strict=True):
            np.testing.assert_array_equal(expected, actual)
    assert len(graphs.graphs.cache) <= 8


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_evicted_graph_pools_do_not_accumulate():
    model = ChessNet(ModelConfig(32, 2)).to(configure_device("cuda"))
    evaluator = NetworkEvaluator(model, cuda_graphs=True)
    states = np.zeros((48, 119), dtype=np.uint64)
    actions = np.zeros((48, 1), dtype=np.int16)

    def cycle():
        # More shapes than cache slots forces fresh captures on each pass.
        for n in range(48, 36, -1):
            evaluator(states[:n], actions[:n])
        return torch.cuda.memory_reserved()

    initial = cycle()
    cycle()
    assert cycle() <= initial * 1.5 + 32 * 2**20
