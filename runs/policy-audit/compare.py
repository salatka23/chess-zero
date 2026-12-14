"""Reproduce the two policy objectives on matched batches. No checkpoints are written.

Run from the root with .venv/Scripts/python.exe runs/policy-audit/compare.py.
The score rows give match positions first and random play second. For each,
the columns are legal top-1 count, percentage, and mean legal softmax mass (%).
"""

import copy
import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from azchess.chess_state import Position, action_index
from azchess.graphs import PackedDecoder, legal_logits
from azchess.network import configure_device
from azchess.search import pad_actions
from azchess.training import load_checkpoint, restore_model

folder = Path("runs/hour-20261213-224941")
device = configure_device("cuda")
torch.set_num_threads(2)


def games():
    for g in json.loads((folder / "match.json").read_text())["games"]:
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


t = perf_counter()
d = load_checkpoint(folder / "after-1h.pt")
torch.backends.cudnn.deterministic = True
decode = PackedDecoder(device)
replay = {k: v.to(device) for k, v in d["replay"].items()}
replay_states = {s.tobytes() for s in d["replay"]["states"].numpy()}
assert torch.allclose(replay["policy"].sum(1), torch.ones(len(replay["states"]), device=device))
assert torch.all(replay["policy"][replay["actions"] < 0] == 0)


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
    print(len(seen), "positions, overlap with replay", len(seen & replay_states))
    assert seen.isdisjoint(replay_states)
    return torch.from_numpy(np.stack(states).view(np.int64)).to(device), torch.from_numpy(
        pad_actions(actions)
    ).to(device).long()


sets = [data(games()), data(random_games())]


@torch.inference_mode()
def score(net):
    net.eval()
    scores = []
    for states, acts in sets:
        n, prob = 0, 0
        for s, a in zip(states.split(256), acts.split(256)):
            y, _ = net(decode(s))
            n += (y.argmax(1, keepdim=True) == a).any(1).sum()
            prob += (y.softmax(1).gather(1, a.clamp_min(0)) * (a >= 0)).sum()
        scores.append([int(n), float(n) / len(states) * 100, float(prob) / len(states) * 100])
    return scores


print("unmodified", score(restore_model(d, device)))
results = {}
for seed in [213, 431, 963]:
    rows = torch.from_numpy(
        np.random.default_rng(seed).integers(len(replay["states"]), size=(512, 128))
    ).to(device)
    for mode in ("masked", "full"):
        net = restore_model(d, device).train()
        opt = torch.optim.SGD(net.parameters(), lr=0.01, momentum=0.9, weight_decay=1e-4)
        opt.load_state_dict(copy.deepcopy(d["optimizer"]))
        for idx in rows:
            x = decode(replay["states"].index_select(0, idx))
            acts = replay["actions"].index_select(0, idx).long()
            policy = replay["policy"].index_select(0, idx)
            values = replay["values"].index_select(0, idx)
            opt.zero_grad(set_to_none=True)
            logits, v = net(x)
            if mode == "masked":
                p = F.cross_entropy(legal_logits(logits, acts), policy)
            else:
                full = torch.zeros_like(logits).scatter_add_(1, acts.clamp_min(0), policy)
                p = F.cross_entropy(logits, full)
            loss = p + F.mse_loss(v, values)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5, error_if_nonfinite=True)
            opt.step()
        z = score(net)
        print(seed, mode, z, round(perf_counter() - t, 2))
        results.setdefault(mode, []).append(z)
for k, v in results.items():
    print(k, "mean", np.array(v).mean(0))
