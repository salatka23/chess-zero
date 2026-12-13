"""Reproduce the FP32 baseline with a fixed sample from a real replay buffer."""

import platform
import time
from pathlib import Path
from statistics import median

import numpy as np
import torch

from .chess_state import unpack
from .search import NetworkEvaluator
from .training import Replay, restore_model


@torch.inference_mode()
def benchmark(
    path: Path, device: torch.device, batch_size: int | None, repeats: int, reference: Path | None = None
) -> dict:
    data = torch.load(path, map_location="cpu", weights_only=True)
    model = restore_model(data, device)
    if "replay" in data:
        replay = Replay.restore(data["replay"])
        batch_size = batch_size or 16
        rng = np.random.default_rng(2026)
        size = len(replay.states)
        rows = rng.choice(size, size=batch_size, replace=batch_size > size)
        states, actions = replay.states[rows], replay.actions[rows]
        iteration = data["iteration"]
    else:
        states = data["states"].numpy().view(np.uint64)
        actions = data["actions"].numpy()
        if batch_size is not None and batch_size != len(states):
            raise ValueError(f"This reference has a fixed batch size of {len(states)}")
        batch_size = len(states)
        iteration = data["metrics"]["iteration"]
    x = torch.from_numpy(unpack(states)).to(device)
    evaluate = NetworkEvaluator(model)

    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def measure(fn, count):
        sync()
        start = time.perf_counter()
        for _ in range(count):
            fn()
        sync()
        return (time.perf_counter() - start) * 1000 / count

    def forward():
        return model(x)

    def full_batch():
        return evaluate(states, actions)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    first_ms = measure(forward, 1)
    for _ in range(10):
        forward()
        full_batch()
    forward_ms, evaluation_ms = [], []
    for trial in range(5):
        order = [(forward, forward_ms), (full_batch, evaluation_ms)]
        if trial % 2:
            order.reverse()
        for fn, times in order:
            times.append(measure(fn, repeats))
    policy, values = full_batch()
    if not np.allclose(policy.sum(axis=1), 1.0, atol=1e-5) or np.any(policy[actions < 0]):
        raise ValueError("Invalid legal policy")
    metrics = {
        "device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "platform": platform.platform(),
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "fp32",
        "tf32": False,
        "iteration": iteration,
        "model": data["model_config"],
        "batch_size": batch_size,
        "repeats_per_trial": repeats,
        "first_forward_ms": first_ms,
        "forward_ms": median(forward_ms),
        "forward_positions_per_s": batch_size * 1000 / median(forward_ms),
        "evaluator_ms": median(evaluation_ms),
        "evaluator_positions_per_s": batch_size * 1000 / median(evaluation_ms),
        "forward_trials_ms": forward_ms,
        "evaluator_trials_ms": evaluation_ms,
        "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20
        if device.type == "cuda"
        else None,
    }
    if "replay" not in data:
        original = data["policy"].numpy()
        metrics.update(
            max_policy_error=float(np.abs(policy - original).max()),
            max_value_error=float(np.abs(values - data["values"].numpy()).max()),
            top_move_agreement=float((policy.argmax(1) == original.argmax(1)).mean()),
        )
    if reference is not None:
        reference.parent.mkdir(parents=True, exist_ok=True)
        with reference.open("xb") as file:
            torch.save(
                {
                    "metrics": metrics,
                    "model_config": data["model_config"],
                    "weights": model.state_dict(),
                    "states": torch.from_numpy(states.view(np.int64)),
                    "actions": torch.from_numpy(actions),
                    "policy": torch.from_numpy(policy.copy()),
                    "values": torch.from_numpy(values.copy()),
                },
                file,
            )
    return metrics
