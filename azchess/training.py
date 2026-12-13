"""Bounded replay, policy/value learning, and portable iteration checkpoints."""

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .chess_state import unpack
from .graphs import PackedDecoder
from .network import ChessNet, ModelConfig
from .search import NetworkEvaluator, legal_logits, pad_actions, resolve_backend
from .selfplay import Sample, self_play

_GRAPH_WARMUP = 3


@dataclass(frozen=True)
class TrainConfig:
    games: int = 16
    simulations: int = 32
    max_plies: int = 256
    sample_plies: int = 30
    replay_size: int = 50_000
    batch_size: int = 128
    steps: int = 64
    lr: float = 0.01
    seed: int = 42


@dataclass
class Replay:
    # Store only legal actions. Width grows with the largest legal set observed.
    states: np.ndarray
    actions: np.ndarray
    policy: np.ndarray
    values: np.ndarray

    @classmethod
    def from_samples(cls, samples: list[Sample]) -> "Replay":
        actions = pad_actions([s.actions for s in samples])
        policy = np.zeros(actions.shape, dtype=np.float32)
        for row, sample in zip(policy, samples):
            row[: len(sample.policy)] = sample.policy
        return cls(
            np.stack([s.state for s in samples]),
            actions,
            policy,
            np.array([s.value for s in samples], dtype=np.float32),
        )

    def append(self, previous: "Replay | None", capacity: int) -> "Replay":
        def combine(name: str, pad: int = 0) -> np.ndarray:
            new = getattr(self, name)
            if previous is None or len(new) >= capacity:
                return new[-capacity:].copy()
            old = getattr(previous, name)[-(capacity - len(new)) :]
            if old.ndim == 2 and old.shape[1] != new.shape[1]:
                width = max(old.shape[1], new.shape[1])
                out = np.full((len(old) + len(new), width), pad, dtype=new.dtype)
                out[: len(old), : old.shape[1]] = old
                out[len(old) :, : new.shape[1]] = new
                return out
            return np.concatenate((old, new))

        return Replay(combine("states"), combine("actions", -1), combine("policy"), combine("values"))

    def tensors(self) -> dict[str, torch.Tensor]:
        # A signed view preserves all bits on PyTorch versions without uint64 serialization.
        return {
            "states": torch.from_numpy(self.states.view(np.int64)),
            "actions": torch.from_numpy(self.actions),
            "policy": torch.from_numpy(self.policy),
            "values": torch.from_numpy(self.values),
        }

    @classmethod
    def restore(cls, saved: dict[str, torch.Tensor]) -> "Replay":
        return cls(
            saved["states"].numpy().view(np.uint64),
            saved["actions"].numpy(),
            saved["policy"].numpy(),
            saved["values"].numpy(),
        )


def _backward(model, x, actions, target, results):
    logits, values = model(x)
    policy_loss = F.cross_entropy(legal_logits(logits, actions), target)
    value_loss = F.mse_loss(values, results)
    (policy_loss + value_loss).backward()
    return torch.stack([policy_loss.detach(), value_loss.detach()])


def _graph_losses(
    model: ChessNet,
    optimizer: torch.optim.Optimizer,
    replay: Replay,
    config: TrainConfig,
    rng: np.random.Generator,
    stream: torch.cuda.Stream,
) -> torch.Tensor:
    """Run on a side stream, with one host check between backward and SGD."""
    device = stream.device
    decode = PackedDecoder(device)
    memory = {k: v.to(device) for k, v in replay.tensors().items()}
    rows = torch.empty(config.batch_size, dtype=torch.long, device=device)
    losses = torch.empty((config.steps, 2), dtype=torch.float32, device=device)

    def sample():
        indices = rng.integers(len(replay.states), size=config.batch_size)
        rows.copy_(torch.from_numpy(indices), non_blocking=True)

    def backward():
        batch = {k: v.index_select(0, rows) for k, v in memory.items()}
        loss = _backward(
            model, decode(batch["states"]), batch["actions"].long(), batch["policy"], batch["values"]
        )
        grads = [p.grad for p in model.parameters() if p.grad is not None]
        norm = torch.nn.utils.get_total_norm(grads)
        return loss, norm, torch.isfinite(norm)

    def update(norm):
        torch.nn.utils.clip_grads_with_norm_(model.parameters(), max_norm=5, total_norm=norm)
        optimizer.step()

    def check(finite):
        if not finite.item():
            raise RuntimeError("The total norm of gradients is non-finite")

    # Warm up on real steps so BatchNorm and momentum advance exactly once per batch.
    for step in range(_GRAPH_WARMUP):
        sample()
        optimizer.zero_grad(set_to_none=True)
        loss, norm, finite = backward()
        check(finite)
        update(norm)
        losses[step].copy_(loss)

    # Capture with grad=None so each replay writes fresh gradients to fixed addresses.
    gradients = torch.cuda.CUDAGraph()
    sgd = torch.cuda.CUDAGraph()
    optimizer.zero_grad(set_to_none=True)
    with torch.cuda.graph(gradients, stream=stream):
        loss, norm, finite = backward()
    with torch.cuda.graph(sgd, stream=stream):
        update(norm)

    # A host read inside capture is illegal. Split the graphs to retain the
    # eager path's non-finite guard before clipping or changing any weights.
    for step in range(_GRAPH_WARMUP, config.steps):
        sample()
        gradients.replay()
        check(finite)
        sgd.replay()
        losses[step].copy_(loss)
    return losses


def learn(
    model: ChessNet,
    optimizer: torch.optim.Optimizer,
    replay: Replay,
    config: TrainConfig,
    rng: np.random.Generator,
    *,
    cuda_graphs: bool = False,
) -> dict:
    model.train()
    device = next(model.parameters()).device
    if cuda_graphs and config.steps > _GRAPH_WARMUP:
        stream = torch.cuda.Stream(device=device)
        stream.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(stream):
            losses = _graph_losses(model, optimizer, replay, config, rng, stream)
            policy, value = losses.mean(dim=0).tolist()
    else:
        batches = []
        for _ in range(config.steps):
            rows = rng.integers(len(replay.states), size=config.batch_size)
            x = torch.from_numpy(unpack(replay.states[rows])).to(device)
            actions = torch.as_tensor(replay.actions[rows], device=device, dtype=torch.long)
            target = torch.from_numpy(replay.policy[rows]).to(device)
            results = torch.from_numpy(replay.values[rows]).to(device)
            optimizer.zero_grad(set_to_none=True)
            batches.append(_backward(model, x, actions, target, results))
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5, error_if_nonfinite=True)
            optimizer.step()
        policy, value = torch.stack(batches).mean(dim=0).tolist()
    return {"policy_loss": policy, "value_loss": value}


def load_checkpoint(path: Path) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    if data.get("format") != 1:
        raise ValueError(f"Expected a training checkpoint (latest.pt) in {path}")
    return data


def restore_model(data: dict, device: torch.device) -> ChessNet:
    model = ChessNet(ModelConfig(**data["model_config"]))
    model.load_state_dict(data["weights"])
    return model.to(device).eval()


def load_evaluator(path: Path, device: torch.device, *, cuda_graphs: bool = False) -> NetworkEvaluator:
    """Both full training checkpoints and frozen benchmark references carry weights."""
    data = torch.load(path, map_location="cpu", weights_only=True)
    return NetworkEvaluator(restore_model(data, device), cuda_graphs=cuda_graphs)


def train(
    run: Path,
    iterations: int,
    device: torch.device,
    *,
    resume: Path | None = None,
    model_config: ModelConfig | None = None,
    backend: str = "auto",
    cuda_graphs: bool = False,
    overlap: bool = False,
    **settings,
) -> Path:
    backend = resolve_backend(backend)
    if overlap and (backend != "cpp" or not cuda_graphs or device.type != "cuda"):
        raise ValueError("--overlap requires C++ search, --cuda-graphs and CUDA")
    run.mkdir(parents=True, exist_ok=True)
    latest = run / "latest.pt"
    if latest.exists() and (resume is None or latest.resolve() != resume.resolve()):
        raise FileExistsError(f"{latest} already exists. Use --resume {latest} or a fresh --run.")
    data = load_checkpoint(resume) if resume is not None else None
    if data and (model_config is not None or "seed" in settings):
        raise ValueError("A resumed run inherits the model shape and RNG state.")
    config = TrainConfig(**{**(data["train_config"] if data else {}), **settings})
    rng = np.random.default_rng(config.seed)
    torch.manual_seed(config.seed)
    model = restore_model(data, device) if data else ChessNet(model_config or ModelConfig()).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=config.lr, momentum=0.9, weight_decay=1e-4)
    replay = None
    start = 0
    if data:
        optimizer.load_state_dict(data["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = config.lr
        replay = Replay.restore(data["replay"])
        rng.bit_generator.state = data["numpy_rng"]
        torch.set_rng_state(data["torch_rng"])
        start = data["iteration"]
        del data

    print(
        json.dumps(
            {
                "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
                "precision": "fp32",
                "backend": backend,
                "cuda_graphs": cuda_graphs,
                "overlap": overlap,
                "parameters": sum(p.numel() for p in model.parameters()),
                "model": asdict(model.config),
                "training": asdict(config),
                "start": start,
            }
        ),
        flush=True,
    )
    for iteration in range(start + 1, start + iterations + 1):
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        before = time.perf_counter()
        evaluator = NetworkEvaluator(model, cuda_graphs=cuda_graphs, overlap=overlap)
        games = self_play(
            evaluator,
            rng,
            config.games,
            config.simulations,
            config.max_plies,
            config.sample_plies,
            backend,
        )
        played = time.perf_counter()
        samples = [sample for game in games for sample in game.samples]
        replay = Replay.from_samples(samples).append(replay, config.replay_size)
        losses = learn(model, optimizer, replay, config, rng, cuda_graphs=cuda_graphs)
        trained = time.perf_counter()
        metrics = {
            "iteration": iteration,
            "backend": backend,
            "cuda_graphs": cuda_graphs,
            "overlap": overlap,
            "positions": len(samples),
            "replay": len(replay.states),
            "white_wins": sum(g.result == "1-0" for g in games),
            "black_wins": sum(g.result == "0-1" for g in games),
            "draws": sum(g.result == "1/2-1/2" for g in games),
            "ply_limit_draws": sum(g.reason == "ply_limit" for g in games),
            "selfplay_s": played - before,
            "train_s": trained - played,
            "evaluations": evaluator.positions,
            "inference_batches": evaluator.calls,
            "second_lane_batches": evaluator.second_lane_calls,
            "evaluator_s": evaluator.elapsed_s,
            "inference_graph_captures": evaluator.graphs.captures if evaluator.graphs else 0,
            "inference_graph_capture_s": evaluator.graphs.capture_s if evaluator.graphs else 0.0,
            "evals_per_s": evaluator.positions / (played - before),
            "mean_inference_batch": evaluator.positions / evaluator.calls,
            "train_samples_per_s": config.steps * config.batch_size / (trained - played),
            "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
            if device.type == "cuda"
            else None,
            "peak_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20
            if device.type == "cuda"
            else None,
            **losses,
        }
        tmp = latest.with_suffix(".pt.tmp")
        torch.save(
            {
                "format": 1,
                "iteration": iteration,
                "model_config": asdict(model.config),
                "train_config": asdict(config),
                "weights": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "replay": replay.tensors(),
                "numpy_rng": rng.bit_generator.state,
                "torch_rng": torch.get_rng_state(),
            },
            tmp,
        )
        tmp.replace(latest)
        with (run / "metrics.jsonl").open("a", encoding="utf-8") as log:
            log.write(json.dumps(metrics) + "\n")
        with (run / "games.jsonl").open("a", encoding="utf-8") as log:
            for game in games:
                log.write(json.dumps({"iteration": iteration, **game.record()}) + "\n")
        print(json.dumps(metrics), flush=True)
    return latest
