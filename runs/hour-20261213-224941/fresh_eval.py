"""Read-only CPU check. Score the next batch before and after the learner saw it."""

import io
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

folder = Path(__file__).resolve().parent
root = folder.parents[1]
sys.path.insert(0, str(root))
from azchess.chess_state import unpack
from azchess.search import legal_logits
from azchess.training import load_checkpoint, restore_model

torch.set_num_threads(2)
torch.set_num_interop_threads(1)
device = torch.device("cpu")
start = restore_model(load_checkpoint(folder / "before.pt"), device)
meta = json.loads((folder / "started.json").read_text())
stop = datetime.fromisoformat(meta["start"]).timestamp() + meta["duration_s"] + 90
metrics = folder / "metrics.jsonl"
latest = root / "runs/fp32/latest.pt"
dest = folder / "fresh_eval.jsonl"


@torch.inference_mode()
def score(model, x, actions, target, result):
    policy, values = [], []
    for batch in x.split(128):
        p, v = model(batch)
        policy.append(p)
        values.append(v)
    y = torch.cat(values)
    logits = legal_logits(torch.cat(policy), actions)
    ce = torch.nn.functional.cross_entropy(logits, target)
    entropy = -(target * target.clamp_min(1.0e-30).log()).sum(1).mean()
    return {
        "mse": float((y - result).square().mean()),
        "policy_ce": float(ce),
        "policy_kl": float(ce - entropy),
    }


def peek(expected):
    # Read a short-lived byte snapshot right after the writer has closed the file.
    raw = latest.read_bytes()
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    if state["iteration"] != expected:
        raise ValueError(f"Expected {expected}, found {state['iteration']}")
    return state


previous = None
seen = None
while time.time() < stop and not (folder / "stop").exists():
    row = json.loads(metrics.read_text().splitlines()[-1])
    i = row["iteration"]
    if i != seen:
        if previous is not None and i == seen + 1:
            t = time.perf_counter()
            state = peek(i)
            replay = state["replay"]
            # This iteration's newly played positions always occupy the tail.
            n = min(row["positions"], len(replay["states"]))
            k = min(1024, n)
            picks = np.random.default_rng(32827 + i).choice(n, k, replace=False) - n
            items = {name: v[picks] for name, v in replay.items()}
            x = torch.from_numpy(unpack(items["states"].numpy().view(np.uint64)))
            values = items["values"]
            args = x, items["actions"].long(), items["policy"], values
            record = {
                "iteration": i,
                "elapsed_s": row["elapsed_s"],
                "sample": k,
                "predict_draw_mse": float(values.square().mean()),
                "before_run": score(start, *args),
                "before_update": score(previous, *args),
                "after_update": score(restore_model(state, device), *args),
            }
            record["cpu_wall_s"] = time.perf_counter() - t
            print(json.dumps(record), flush=True)
            with dest.open("a") as f:
                print(json.dumps(record), file=f)
            del state, replay
            previous = None
        if seen is None or i % 5 == 0:
            previous = restore_model(peek(i), device)
        seen = i
    if (folder / "finished.json").exists():
        break
    time.sleep(1.2)
