import argparse
import json
import math
from dataclasses import fields
from pathlib import Path

import chess
import numpy as np

from .benchmark import benchmark
from .chess_state import Position
from .match import match
from .network import ModelConfig, configure_device
from .search import resolve_backend, search
from .training import TrainConfig, load_evaluator, train


def positive(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return value


def nonnegative(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return value


def learning_rate(text: str) -> float:
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("expected a finite positive learning rate")
    return value


def main():
    parser = argparse.ArgumentParser(prog="python -m azchess")
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train", help="run self-play and SGD iterations")
    training.add_argument(
        "--run", type=Path, help="output directory (defaults to runs/fp32 or resume directory)"
    )
    training.add_argument("--resume", type=Path, help="continue a latest.pt checkpoint")
    training.add_argument(
        "--overlap", action="store_true", help="overlap C++ self-play and CUDA Graph inference"
    )
    budget = training.add_mutually_exclusive_group()
    budget.add_argument("--iterations", type=positive, help="additional iterations (default 1)")
    budget.add_argument(
        "--seconds", type=positive, help="finish the iteration in progress after this many seconds"
    )
    training.add_argument(
        "--checkpoint-every", type=positive, default=1, help="save every N iterations and at completion"
    )
    training.add_argument(
        "--eval-positions", type=nonnegative, default=0, help="score N new positions before each update"
    )
    for option in (*fields(ModelConfig), *fields(TrainConfig)):
        kind = {"sample_plies": nonnegative, "seed": nonnegative, "lr": learning_rate}.get(
            option.name, positive
        )
        training.add_argument(
            "--" + option.name.replace("_", "-"), type=kind, help=f"initial default {option.default}"
        )
    analysis = commands.add_parser("analyze", help="search a position using a checkpoint")
    analysis.add_argument("--fen", default=chess.STARTING_FEN)
    analysis.add_argument("--moves", nargs="*", default=[], help="UCI moves after the supplied position")
    analysis.add_argument("--simulations", type=positive, default=128)
    bench = commands.add_parser("bench", help="time FP32 inference on real replay positions")
    bench.add_argument("--batch-size", type=positive, help="16 by default, fixed for a saved reference")
    bench.add_argument("--repeats", type=positive, default=50)
    bench.add_argument(
        "--save-reference", type=Path, help="new file for fixed weights, inputs and outputs"
    )
    arena = commands.add_parser("match", help="compare two checkpoints with colors swapped")
    arena.add_argument("candidate", type=Path)
    arena.add_argument("opponent", type=Path)
    arena.add_argument("--pairs", type=positive, default=8)
    arena.add_argument("--seed", type=nonnegative, default=123)
    arena.add_argument("--simulations", type=positive, default=32)
    arena.add_argument("--max-plies", type=positive, default=256, help="plies after the opening")
    arena.add_argument("--save-games", type=Path, help="new JSON file with moves and results")
    for sub in (analysis, bench):
        sub.add_argument("checkpoint", type=Path)
    for sub in (training, analysis, bench, arena):
        sub.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    for sub in (training, analysis, arena):
        sub.add_argument(
            "--cuda-graphs", action="store_true", help="capture FP32 inference and training on CUDA"
        )
        sub.add_argument(
            "--backend",
            choices=("auto", "python", "cpp"),
            default="auto",
            help="search implementation (auto uses C++ when built)",
        )
    args = parser.parse_args()
    device = configure_device(args.device)
    if args.command == "train":
        run = args.run or (args.resume.parent if args.resume else Path("runs/fp32"))
        settings = {k: v for k, v in vars(args).items() if v is not None}
        model = {f.name: settings[f.name] for f in fields(ModelConfig) if f.name in settings}
        config = {f.name: settings[f.name] for f in fields(TrainConfig) if f.name in settings}
        if args.resume and (model or "seed" in config):
            parser.error("--resume inherits --channels, --blocks and --seed")
        latest = train(
            run,
            None if args.seconds else args.iterations or 1,
            device,
            seconds=args.seconds,
            checkpoint_every=args.checkpoint_every,
            eval_positions=args.eval_positions,
            resume=args.resume,
            backend=args.backend,
            cuda_graphs=args.cuda_graphs,
            overlap=args.overlap,
            model_config=ModelConfig(**model) if model else None,
            **config,
        )
        print(f"Saved {latest}")
    elif args.command == "bench":
        print(
            json.dumps(
                benchmark(args.checkpoint, device, args.batch_size, args.repeats, args.save_reference),
                indent=2,
            )
        )
    elif args.command == "match":
        results = match(
            load_evaluator(args.candidate, device, cuda_graphs=args.cuda_graphs),
            load_evaluator(args.opponent, device, cuda_graphs=args.cuda_graphs),
            args.pairs,
            args.simulations,
            args.max_plies,
            args.seed,
            backend=resolve_backend(args.backend),
        )
        if args.save_games:
            args.save_games.parent.mkdir(parents=True, exist_ok=True)
            with args.save_games.open("x", encoding="utf-8") as file:
                json.dump(results, file)
        print(json.dumps({k: v for k, v in results.items() if k != "games"}))
    else:
        try:
            board = chess.Board(args.fen)
            if not board.is_valid():
                parser.error("invalid chess position")
            for uci in args.moves:
                move = chess.Move.from_uci(uci)
                if move not in board.legal_moves:
                    parser.error(f"illegal move {uci}")
                board.push(move)
        except ValueError as exc:
            parser.error(str(exc))
        pos = Position(board)
        if outcome := pos.outcome():
            print(outcome.result(), outcome.termination.name)
            return
        evaluator = load_evaluator(args.checkpoint, device, cuda_graphs=args.cuda_graphs)
        (root,) = search([pos], evaluator, args.simulations, backend=args.backend)
        print("move   visits    Q (side to move)    prior")
        for i in np.argsort(-root.visits, kind="stable")[:5]:
            if root.visits[i]:
                print(
                    f"{root.moves[i].uci():5}  {root.visits[i]:5}    "
                    f"{root.total[i] / root.visits[i]:+8.4f}             {root.prior[i]:.2%}"
                )


if __name__ == "__main__":
    main()
