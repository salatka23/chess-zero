"""Evaluate both frozen checkpoints on the two fixed suites from the previous audit."""

import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from azchess.chess_state import Position, action_index
from azchess.graphs import PackedDecoder
from azchess.network import configure_device
from azchess.search import pad_actions
from azchess.training import load_checkpoint, restore_model

folder = Path(__file__).resolve().parent
previous = folder.parent / "hour-20261213-224941"
device = configure_device("cuda")
torch.set_num_threads(2)


def games():
    for g in json.loads((previous / "match.json").read_text())["games"]:
        pos = Position()
        for i, m in enumerate(g["moves"]):
            move = pos.board.parse_uci(m)
            if i >= 4:
                yield pos
            pos.push(move)


def random_games():
    rng = np.random.default_rng(8149)
    for i in range(128):
        pos = Position()
        for j in range(100):
            if pos.outcome() is not None:
                break
            if j >= 4:
                yield pos
            legal = list(pos.board.legal_moves)
            pos.push(legal[rng.integers(len(legal))])


torch.backends.cudnn.deterministic = True
decode = PackedDecoder(device)


def data(games):
    states, actions, seen = [], [], set()
    for pos in games:
        s = pos.pack()
        b = s.tobytes()
        if b in seen:
            continue
        seen.add(b)
        states.append(s)
        actions.append(
            np.asarray([action_index(m, pos.board.turn) for m in pos.board.legal_moves], dtype=np.int16)
        )
    return torch.from_numpy(np.stack(states).view(np.int64)).to(device), torch.from_numpy(
        pad_actions(actions)
    ).to(device).long()


sets = [data(games()), data(random_games())]


@torch.inference_mode()
def score(net):
    net.eval()
    scores = {}
    for name, (states, acts) in zip(("match", "random"), sets, strict=True):
        n, prob = 0, 0
        for s, a in zip(states.split(256), acts.split(256)):
            y, _ = net(decode(s))
            n += (y.argmax(1, keepdim=True) == a).any(1).sum()
            prob += (y.softmax(1).gather(1, a.clamp_min(0)) * (a >= 0)).sum()
        scores[name] = {
            "positions": len(states),
            "legal_count": int(n),
            "raw_legal_pct": float(n) / len(states) * 100,
            "legal_mass_pct": float(prob) / len(states) * 100,
        }
    return scores


summary = {}
for path in ("before.pt", "after-1h.pt"):
    d = load_checkpoint(folder / path)
    summary[path] = score(restore_model(d, device))
    summary[path]["iteration"] = d["iteration"]
    del d
assert summary["before.pt"]["match"]["legal_count"] == 25485
assert summary["before.pt"]["random"]["legal_count"] == 11896
print(json.dumps(summary, indent=2))
(folder / "legality.json").write_text(json.dumps(summary, indent=2) + "\n")
