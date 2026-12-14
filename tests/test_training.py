import json

import numpy as np
import pytest
import torch

from azchess.benchmark import benchmark
from azchess.chess_state import ACTIONS, PLANES, unpack
from azchess.network import ChessNet, ModelConfig, configure_device
from azchess.search import NetworkEvaluator, legal_logits
from azchess.training import (
    Replay,
    TrainConfig,
    learn,
    load_checkpoint,
    policy_cross_entropy,
    restore_model,
    train,
)


@pytest.fixture(scope="module", autouse=True)
def limit_threads():
    current = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(current)


def test_search_mask_excludes_padding_and_illegal_logits():
    logits = torch.tensor([[2.0, 1000.0, 2.0]], requires_grad=True)
    legal = torch.tensor([[0, 2, -1]])
    masked = legal_logits(logits, legal)
    loss = torch.nn.functional.cross_entropy(masked, torch.tensor([[0.75, 0.25, 0.0]]))
    assert loss.item() == pytest.approx(np.log(2))
    loss.backward()
    torch.testing.assert_close(logits.grad, torch.tensor([[-0.25, 0.0, 0.25]]))


def test_sparse_visits_match_full_policy_loss_and_gradients():
    logits = torch.tensor([[2.0, 4.0, 2.0], [1.0, 3.0, -2.0]], requires_grad=True)
    actions = torch.tensor([[0, 2, -1], [1, -1, -1]])
    target = torch.tensor([[0.75, 0.25, 0.0], [1.0, 0.0, 0.0]])
    dense = torch.tensor([[0.75, 0.0, 0.25], [0.0, 1.0, 0.0]])
    loss = policy_cross_entropy(logits, actions, target)
    reference = torch.nn.functional.cross_entropy(logits, dense)
    torch.testing.assert_close(loss, reference)
    actual = torch.autograd.grad(loss, logits)[0]
    torch.testing.assert_close(actual, torch.autograd.grad(reference, logits)[0])
    assert actual[0, 1] > 0 and actual[1, 0] > 0


def test_timed_training_saves_final_and_fresh_evaluation_preserves_rng(tmp_path):
    settings = {
        "model_config": ModelConfig(8, 1),
        "games": 3,
        "simulations": 2,
        "max_plies": 6,
        "batch_size": 4,
        "steps": 2,
        "seed": 7,
        "backend": "python",
    }
    device = torch.device("cpu")
    timed = train(
        tmp_path / "timed",
        None,
        device,
        seconds=1e-8,
        checkpoint_every=10,
        eval_positions=10,
        **settings,
    )
    ref = train(tmp_path / "ref", 1, device, **settings)
    a, b = load_checkpoint(timed), load_checkpoint(ref)
    assert a["iteration"] == 1 and a["policy_objective"] == "full"
    assert a["numpy_rng"] == b["numpy_rng"]
    for key in ("weights", "replay", "optimizer", "torch_rng"):
        torch.testing.assert_close(a[key], b[key], rtol=0, atol=0)
    row = json.loads((timed.parent / "metrics.jsonl").read_text())
    assert row["checkpoint"] and row["elapsed_s"] > 0
    fresh = row["fresh"]
    assert 0 <= fresh["raw_legal"] <= fresh["positions"] == 10
    assert fresh["policy_loss"] > fresh["legal_policy_loss"]


@pytest.mark.parametrize("name", ["cpu", "cuda"])
def test_fp32_network(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    device = configure_device(name)
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32
    model = ChessNet(ModelConfig(16, 2)).to(device)
    x = torch.randn(4, PLANES, 8, 8, device=device)
    logits, values = model(x)
    assert logits.dtype == values.dtype == torch.float32
    assert logits.shape == (4, ACTIONS)
    assert values.shape == (4,) and values.abs().max() <= 1
    (logits.square().mean() + values.square().mean()).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_periodic_saves_keep_all_metrics_and_final_partial_interval(tmp_path):
    latest = train(
        tmp_path,
        3,
        torch.device("cpu"),
        model_config=ModelConfig(8, 1),
        games=2,
        simulations=2,
        max_plies=6,
        batch_size=4,
        steps=1,
        checkpoint_every=2,
        backend="python",
    )
    rows = [json.loads(r) for r in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert [r["checkpoint"] for r in rows] == [False, True, True]
    assert len((tmp_path / "games.jsonl").read_text().splitlines()) == 6
    assert load_checkpoint(latest)["iteration"] == 3


@pytest.mark.parametrize(
    ("iterations", "seconds"), [(None, None), (1, 1), (0, None), (None, float("nan"))]
)
def test_invalid_training_budget(tmp_path, iterations, seconds):
    with pytest.raises(ValueError):
        train(tmp_path, iterations, torch.device("cpu"), seconds=seconds)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_training_graphs_match_eager_across_iterations(tmp_path):
    device = configure_device("cuda")
    runs = [tmp_path / "eager", tmp_path / "graphs"]
    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        for i, run in enumerate(runs):
            train(
                run,
                2,
                device,
                model_config=ModelConfig(16, 1),
                games=4,
                simulations=3,
                max_plies=9,
                batch_size=8,
                steps=9,
                seed=7,
                backend="python",
                cuda_graphs=bool(i),
            )
    a, b = [load_checkpoint(run / "latest.pt") for run in runs]
    assert a["numpy_rng"] == b["numpy_rng"]
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    assert (runs[0] / "games.jsonl").read_bytes() == (runs[1] / "games.jsonl").read_bytes()
    for section in ("weights", "replay", "optimizer"):
        torch.testing.assert_close(a[section], b[section], rtol=0, atol=0)
    assert b["weights"]["stem.0.1.num_batches_tracked"].item() == 18
    metrics = [
        [json.loads(row) for row in (run / "metrics.jsonl").read_text().splitlines()] for run in runs
    ]
    for eager, graphs in zip(*metrics, strict=True):
        assert eager["inference_graph_captures"] == eager["inference_graph_capture_s"] == 0
        assert 0 < graphs["inference_graph_captures"] <= graphs["inference_batches"]
        assert 0 < graphs["inference_graph_capture_s"] <= graphs["evaluator_s"] <= graphs["selfplay_s"]
        for loss in ("policy_loss", "value_loss"):
            assert eager[loss] == graphs[loss]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_nonfinite_graph_batch_cannot_update_weights_or_momentum():
    device = configure_device("cuda")
    replay = Replay(
        np.zeros((2, PLANES), dtype=np.uint64),
        np.zeros((2, 1), dtype=np.int16),
        np.ones((2, 1), dtype=np.float32),
        np.array([1.0, np.nan], dtype=np.float32),
    )

    class Rows:
        # Poison only the second replay of the captured backward pass.
        calls = 0

        def integers(self, high, size):
            self.calls += 1
            return np.full(size, int(self.calls == 5), dtype=np.int64)

    def run(steps):
        torch.manual_seed(7)
        model = ChessNet(ModelConfig(16, 1)).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        config = TrainConfig(steps=steps, batch_size=4)
        if steps == 5:
            with pytest.raises(RuntimeError, match="non-finite"):
                learn(model, optimizer, replay, config, Rows(), cuda_graphs=True)
        else:
            learn(model, optimizer, replay, config, Rows(), cuda_graphs=True)
        return list(model.parameters()), optimizer.state_dict()

    with torch.backends.cudnn.flags(benchmark=False, deterministic=True, allow_tf32=False):
        torch.testing.assert_close(run(4), run(5), rtol=0, atol=0)


def test_resume_reproduces_continuous_cpu_run(tmp_path):
    device = configure_device("cpu")
    config = {
        "model_config": ModelConfig(8, 1),
        "games": 3,
        "simulations": 2,
        "max_plies": 6,
        "batch_size": 4,
        "steps": 3,
        "replay_size": 23,
        "seed": 7,
    }
    whole = train(tmp_path / "whole", 2, device, **config)
    run = tmp_path / "resumed"
    first = train(run, 1, device, **config)
    initial = load_checkpoint(first)
    with pytest.raises(FileExistsError):
        train(run, 1, device, **config)
    other = train(run, 1, device, resume=first)
    a, b = load_checkpoint(whole), load_checkpoint(other)
    assert a["iteration"] == b["iteration"] == 2
    assert a["numpy_rng"] == b["numpy_rng"]
    assert torch.equal(a["torch_rng"], b["torch_rng"])
    for section in ("weights", "replay"):
        for key in a[section]:
            assert torch.equal(a[section][key], b[section][key])
    assert not torch.equal(initial["weights"]["stem.0.0.weight"], b["weights"]["stem.0.0.weight"])
    assert (run / "games.jsonl").read_bytes() == (whole.parent / "games.jsonl").read_bytes()
    replay = Replay.restore(b["replay"])
    assert len(replay.states) == 23
    np.testing.assert_array_equal(replay.states[:5], Replay.restore(initial["replay"]).states[-5:])
    np.testing.assert_allclose(replay.policy.sum(1), 1.0, atol=1e-6)
    assert not replay.policy[replay.actions < 0].any()
    assert np.isfinite(unpack(replay.states)).all()
    assert [
        json.loads(line)["iteration"] for line in (run / "metrics.jsonl").read_text().splitlines()
    ] == [1, 2]

    reference = run / "ref.pt"
    metrics = benchmark(other, device, 4, 1, reference)
    assert metrics["iteration"] == 2
    saved = torch.load(reference, weights_only=True, map_location="cpu")
    evaluator = NetworkEvaluator(restore_model(saved, device))
    policy, values = evaluator(saved["states"].numpy().view(np.uint64), saved["actions"].numpy())
    np.testing.assert_allclose(policy, saved["policy"].numpy())
    np.testing.assert_allclose(values, saved["values"].numpy())
    rerun = benchmark(reference, device, None, 1)
    assert rerun["max_policy_error"] == rerun["max_value_error"] == 0.0
    assert rerun["top_move_agreement"] == 1
    with pytest.raises(FileExistsError):
        benchmark(other, device, 4, 1, other)

    fork = train(tmp_path / "new", 1, device, resume=other, games=2, batch_size=8, lr=0.005)
    settings = load_checkpoint(fork)
    assert settings["train_config"]["games"] == 2
    assert settings["optimizer"]["param_groups"][0]["lr"] == 0.005
    assert settings["model_config"] == a["model_config"]
