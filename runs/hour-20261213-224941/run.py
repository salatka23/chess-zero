"""One hour from the saved iteration-four state, with a resumable checkpoint every iteration."""

import hashlib
import json
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

out = Path(__file__).resolve().parent
root = out.parents[1]
sys.path.insert(0, str(root))

from azchess.network import configure_device
from azchess.training import load_checkpoint, train


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


run = root / "runs" / "fp32"
latest = run / "latest.pt"
before = out / "before.pt"
after = out / "after-1h.pt"
settings = {
    "games": 256,
    "steps": 1024,
    "simulations": 32,
    "batch_size": 128,
    "backend": "cpp",
    "cuda_graphs": True,
    "overlap": True,
}
device = configure_device("cuda")
if (out / "finished.json").exists() or after.exists():
    raise RuntimeError("Completed run already archived")
meta_file = out / "started.json"
if not meta_file.exists():
    if digest(before) != digest(latest):
        raise RuntimeError("Starting weights have changed")
    iteration = load_checkpoint(before)["iteration"]
    meta = {
        "start": stamp(),
        "start_iteration": iteration,
        "start_sha256": digest(before),
        "duration_s": 3600,
        "settings": settings,
    }
    meta_file.write_text(json.dumps(meta, indent=2))
else:
    meta = json.loads(meta_file.read_text())
    iteration = load_checkpoint(latest)["iteration"]
elapsed = max(0, (datetime.now().astimezone() - datetime.fromisoformat(meta["start"])).total_seconds())
start = time.perf_counter() - elapsed
print(json.dumps(meta), flush=True)
while time.perf_counter() - start < meta["duration_s"] and not (out / "stop").exists():
    train(run, 1, device, resume=latest, **settings)
    iteration += 1
    elapsed = time.perf_counter() - start
    with (run / "metrics.jsonl").open(encoding="utf-8") as log:
        metric = json.loads(list(log)[-1])
    if metric["iteration"] != iteration:
        raise RuntimeError("Unexpected checkpoint iteration")
    with (out / "metrics.jsonl").open("a", encoding="utf-8") as log:
        print(json.dumps({**metric, "elapsed_s": elapsed, "saved_at": stamp()}), file=log)
    print(f"Completed iteration {iteration}, {elapsed:.2f} seconds elapsed.", flush=True)
elapsed = time.perf_counter() - start
if elapsed >= meta["duration_s"]:
    tmp = out / "after-1h.pt.tmp"
    shutil.copyfile(latest, tmp)
    if digest(tmp) != digest(latest) or load_checkpoint(tmp)["iteration"] != iteration:
        raise RuntimeError("Could not verify the final checkpoint")
    tmp.replace(after)
    end = {"finish": stamp(), "iteration": iteration, "elapsed_s": elapsed, "sha256": digest(after)}
    (out / "finished.json").write_text(json.dumps(end, indent=2))
    print(json.dumps(end), flush=True)
else:
    print("Stopped at a completed iteration, latest.pt is resumable.", flush=True)
