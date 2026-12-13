"""Time equal PUCT workloads from saved games. Require exact agreement at every root."""

import argparse
import hashlib
import json
import random
import tempfile
import time
from pathlib import Path
from statistics import median

import chess
import numpy as np
import torch

from azchess.chess_state import Position
from azchess.network import configure_device
from azchess.search import MIN_OVERLAP_GAMES, NetworkEvaluator, search
from azchess.training import load_checkpoint, restore_model, train


def collect_positions(log: Path, count: int) -> list[Position]:
    positions = []
    with log.open(encoding="utf-8") as games:
        for line in games:
            board = chess.Board()
            moves = json.loads(line)["moves"]
            plies = {int(len(moves) * p) for p in (0.08, 0.30, 0.52, 0.80)}
            for i, move in enumerate(moves):
                if i in plies:
                    positions.append(Position(board))
                board.push_uci(move)
            if len(positions) >= count:
                break
    if len(positions) < count:
        raise ValueError(f"Only {len(positions)} positions available from {log}")
    positions = positions[:count]
    random.Random(5555).shuffle(positions)
    return positions


def measure(positions, batch_size, simulations, backend, evaluator):
    results = []
    eval_seconds = 0.0
    initial = evaluator.positions

    def timed(states, actions):
        nonlocal eval_seconds
        start = time.perf_counter()
        outputs = evaluator(states, actions)
        eval_seconds += time.perf_counter() - start
        return outputs

    start = time.perf_counter()
    for i in range(0, len(positions), batch_size):
        roots = search(positions[i : i + batch_size], timed, simulations, backend=backend)
        results.extend((r.actions, r.visits, r.total, r.prior) for r in roots)
        del roots
    elapsed = time.perf_counter() - start
    count = evaluator.positions - initial
    return results, {
        "seconds": elapsed,
        "evaluator_s": eval_seconds,
        "outside_evaluator_s": elapsed - eval_seconds,
        "evaluations": count,
        "evals_per_s": count / elapsed,
    }


def compare_iterations(args, device, variants):
    """Run isolated branches with identical RNGs, optimizer and model state."""
    torch.backends.cudnn.deterministic = True
    expected = None
    for label, settings in variants.items():
        with tempfile.TemporaryDirectory() as out:
            run = Path(out)
            path = train(
                run,
                1,
                device,
                resume=args.checkpoint,
                **settings,
                games=args.train_games,
                simulations=args.simulations,
                steps=4 * args.train_games,
            )
            metrics = json.loads((run / "metrics.jsonl").read_text())
            data = load_checkpoint(path)
            hashes = {"games": hashlib.sha256((run / "games.jsonl").read_bytes()).hexdigest()}
            sections = {
                "replay": data["replay"].values(),
                "weights": data["weights"].values(),
                "momentum": (s["momentum_buffer"] for s in data["optimizer"]["state"].values()),
            }
            for name, tensors in sections.items():
                digest = hashlib.sha256()
                for tensor in tensors:
                    digest.update(tensor.numpy().tobytes())
                hashes[name] = digest.hexdigest()
            hashes["rng"] = hashlib.sha256(
                json.dumps(data["numpy_rng"], sort_keys=True).encode()
                + data["torch_rng"].numpy().tobytes()
            ).hexdigest()
            if expected is None:
                expected = hashes
            for key, digest in hashes.items():
                if digest != expected[key]:
                    raise AssertionError(f"{label} disagrees with {next(iter(variants))} on {key}")
            seconds = metrics["selfplay_s"] + metrics["train_s"]
            print(
                json.dumps(
                    {
                        "variant": label,
                        "hashes": hashes,
                        "games": args.train_games,
                        "games_per_hour": args.train_games * 3600 / seconds,
                    }
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--games-log", type=Path)
    parser.add_argument("--positions", type=int, default=256)
    parser.add_argument("--batches", nargs="+", type=int, default=[64, 256])
    parser.add_argument("--simulations", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--cuda-graphs", action="store_true", help="also measure C++ with CUDA Graphs")
    parser.add_argument(
        "--compare-overlap",
        action="store_true",
        help="only run paired C++ training iterations with and without CPU/GPU overlap",
    )
    parser.add_argument(
        "--train-games", type=int, help="also compare one complete training iteration per variant"
    )
    args = parser.parse_args()
    if min(*args.batches, args.positions, args.simulations, args.repeats) < 1 or (
        args.train_games is not None and args.train_games < 1
    ):
        parser.error("All counts must be positive")
    device = configure_device(args.device)
    if args.compare_overlap:
        if device.type != "cuda" or (args.train_games or 0) < MIN_OVERLAP_GAMES:
            parser.error(f"--compare-overlap requires CUDA and --train-games >= {MIN_OVERLAP_GAMES}")
        compare_iterations(
            args,
            device,
            {
                "serial": {"backend": "cpp", "cuda_graphs": True},
                "overlap": {"backend": "cpp", "cuda_graphs": True, "overlap": True},
            },
        )
        return
    data = load_checkpoint(args.checkpoint)
    model = restore_model(data, device)
    variants = {"python": ("python", False), "cpp": ("cpp", False)}
    if args.cuda_graphs:
        variants["cpp_graph"] = ("cpp", True)
    positions = collect_positions(
        args.games_log or args.checkpoint.with_name("games.jsonl"), args.positions
    )
    for n in args.batches:
        engines = {
            name: NetworkEvaluator(model, cuda_graphs=graphs) for name, (_, graphs) in variants.items()
        }
        timings = {name: [] for name in engines}
        baseline = None
        for name, engine in engines.items():
            search(positions[:n], engine, 3, backend=variants[name][0])
        for trial in range(args.repeats):
            order = list(engines)
            offset = trial % len(order)
            order = order[offset:] + order[:offset]
            for name in order:
                roots, row = measure(positions, n, args.simulations, variants[name][0], engines[name])
                if baseline is None:
                    baseline = roots
                for i, (expected, actual) in enumerate(zip(baseline, roots, strict=True)):
                    for field, a, b in zip(("actions", "visits", "total", "prior"), expected, actual):
                        if not np.array_equal(a, b):
                            raise AssertionError(f"{name} disagrees on {field} at root {i}")
                timings[name].append(row)
        print(
            json.dumps(
                {
                    "batch": n,
                    "positions": len(positions),
                    "simulations": args.simulations,
                    "iteration": data["iteration"],
                    "exact_roots": True,
                    "median_evals_per_s": {
                        name: median(t["evals_per_s"] for t in runs) for name, runs in timings.items()
                    },
                    "trials": timings,
                }
            ),
            flush=True,
        )
    if args.train_games is not None:
        del engines, engine, model, data
        compare_iterations(
            args,
            device,
            {
                name: {"backend": backend, "cuda_graphs": graphs}
                for name, (backend, graphs) in variants.items()
            },
        )


if __name__ == "__main__":
    main()
