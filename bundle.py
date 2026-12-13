"""Build a local Colab handoff containing only source and explicitly selected data."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--games-log", type=Path, help="include training moves for the search benchmark")
    parser.add_argument("--output", type=Path, default=Path("ai_chess.zip"))
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    sources = [
        root / name
        for name in (
            "pyproject.toml",
            "README.md",
            "bundle.py",
            "colab.ipynb",
            "build_native.py",
            "bench_search.py",
        )
    ]
    sources.extend([root / "native/search.cpp", root / "native/chess.hpp"])
    for folder in ("azchess", "tests"):
        sources.extend(sorted((root / folder).glob("*.py")))
    files = {path.relative_to(root).as_posix(): path for path in sources}
    files["seed/latest.pt"] = args.checkpoint
    if args.reference:
        files["seed/reference.pt"] = args.reference
    if args.games_log:
        files["seed/games.jsonl"] = args.games_log
    for path in files.values():
        if not path.is_file():
            raise FileNotFoundError(path)
    with ZipFile(args.output, "x", ZIP_DEFLATED, compresslevel=2) as archive:
        for name, path in files.items():
            archive.write(path, name)
    print(f"Created {args.output} ({args.output.stat().st_size / 2**20:.1f} MiB)")


if __name__ == "__main__":
    main()
