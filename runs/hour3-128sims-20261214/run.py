"""Third hour starting from the archived iteration-250 checkpoint."""

import hashlib
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root))
from azchess.network import configure_device
from azchess.training import load_checkpoint, train


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


if (out / "started.json").exists():
    raise SystemExit("Run directory already used")
device = configure_device("cuda")
old = root / "runs/hour2-128sims-20261214/after-1h.pt"
before = out / "before.pt"
shutil.copyfile(old, before)
sha = digest(before)
assert sha == "4165f3b0fde1ffb592bf28c28aff2190f508cd249a7d75af7cfaff09273a761f"
assert load_checkpoint(before)["iteration"] == 250
settings = {
    "games": 256,
    "steps": 256,
    "simulations": 128,
    "batch_size": 128,
    "replay_size": 500_000,
    "backend": "cpp",
    "cuda_graphs": True,
    "overlap": True,
    "checkpoint_every": 5,
    "eval_positions": 1024,
}
meta = {
    "start": stamp(),
    "start_iteration": 250,
    "start_sha256": sha,
    "duration_s": 3600,
    "settings": settings,
}
(out / "started.json").write_text(json.dumps(meta, indent=2))
latest = train(out, None, device, resume=before, seconds=meta["duration_s"], **settings)
last = json.loads((out / "metrics.jsonl").read_text().splitlines()[-1])
assert last["elapsed_s"] >= meta["duration_s"] and last["checkpoint"]
assert load_checkpoint(latest)["iteration"] == last["iteration"]
after = out / "after-1h.pt"
latest.replace(after)
end = {
    "finish": stamp(),
    "iteration": last["iteration"],
    "elapsed_s": last["elapsed_s"],
    "sha256": digest(after),
}
(out / "finished.json").write_text(json.dumps(end, indent=2))
print(json.dumps(end), flush=True)
