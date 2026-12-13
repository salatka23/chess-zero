"""Refresh the loss chart and tabular export from this hour's completed iterations."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter, MaxNLocator

folder = Path(__file__).resolve().parent
meta = json.loads((folder / "started.json").read_text())
rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
cfg = meta["settings"]
n = len(rows)
assert n > 0
assert [r["iteration"] for r in rows] == list(
    range(meta["start_iteration"] + 1, meta["start_iteration"] + 1 + n)
)
t = np.array([r["elapsed_s"] for r in rows]) / 60
p = np.array([r["policy_loss"] for r in rows])
v = np.array([r["value_loss"] for r in rows])
assert np.isfinite(p + v).all() and (np.diff(t) > 0).all()
total = p + v
window = min(5, n)
series = [
    ("Total loss", "Policy + value", total, "#2459a7"),
    ("Policy loss", "Cross-entropy over legal moves", p, "#077d72"),
    ("Value loss", "Mean squared error", v, "#ad531f"),
]


def smooth(a):
    return np.convolve(a, np.ones(window) / window, "valid")


with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as f:
    writer = csv.writer(f)
    writer.writerow(
        [
            "iteration",
            "elapsed_seconds",
            "cumulative_games",
            "cumulative_updates",
            "policy_loss",
            "value_loss",
            "total_loss",
            "positions",
            "evaluations",
        ]
    )
    for i, r in enumerate(rows):
        writer.writerow(
            [
                r["iteration"],
                r["elapsed_s"],
                cfg["games"] * (i + 1),
                cfg["steps"] * (i + 1),
                p[i],
                v[i],
                total[i],
                r["positions"],
                r["evaluations"],
            ]
        )

compare = min(10, max(1, n // 2))


def stats(a):
    return {
        "first": float(a[:compare].mean()),
        "last": float(a[-compare:].mean()),
        "change": float(a[-compare:].mean() - a[:compare].mean()),
    }


report = {
    "start_iteration": meta["start_iteration"],
    "end_iteration": rows[-1]["iteration"],
    "elapsed_s": rows[-1]["elapsed_s"],
    "iterations": n,
    "games": cfg["games"] * n,
    "steps": cfg["steps"] * n,
    "compare_window": compare,
    "total": stats(total),
    "policy": stats(p),
    "value": stats(v),
    **{
        k: sum(r[k] for r in rows)
        for k in ("positions", "evaluations", "white_wins", "black_wins", "draws", "ply_limit_draws")
    },
}
(folder / "summary.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
    }
)
fig, axes = plt.subplots(3, 1, figsize=(11.5, 9), sharex=True)
fig.subplots_adjust(left=0.095, right=0.968, top=0.81, bottom=0.096, hspace=0.70)
ink, muted = "#17283c", "#516379"
fig.text(0.032, 0.946, "AZ Chess    /    FP32 self-play", color=ink, fontsize=22, weight="bold")
fig.text(
    0.033,
    0.906,
    f"RTX 5080    •    Iterations {rows[0]['iteration']}–{rows[-1]['iteration']}    •    {n * cfg['games']:,} games    •    {n * cfg['steps']:,} SGD updates",
    color=muted,
    fontsize=11.5,
)
fig.text(
    0.033,
    0.867,
    f"Thin lines show each iteration. Bold lines show the trailing {window}-iteration mean. Each panel has its own scale.",
    color=muted,
    fontsize=10.5,
)
end = max(1, float(t[-1]))
for ax, (name, metric, y, color) in zip(axes, series):
    ax.tick_params(axis="both", colors=muted, length=0, pad=7, labelsize=10)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
    ax.yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec", linewidth=0.9)
    ax.grid(axis="x", color="#ecf1f5", linewidth=0.7)
    ax.set_title(name, loc="left", pad=12, weight="bold", fontsize=13, color=ink)
    ax.set_title(metric, loc="right", pad=12, fontsize=10.5, color=muted)
    ax.plot(t, y, color=color, lw=1.15, alpha=0.36)
    s = smooth(y)
    ax.plot(t[window - 1 :], s, color=color, lw=2.35)
    ax.scatter(t[-1], s[-1], s=38, c=color, zorder=3, edgecolor="white", linewidth=0.9)
    ax.margins(y=0.16)
axes[-1].set_xlim(0, end * 1.013)
if end >= 55:
    axes[-1].set_xticks(range(0, 61, 10))
axes[-1].set_xlabel("Elapsed training time (minutes)", color=muted, labelpad=10)
fig.savefig(folder / "loss.png", dpi=180, facecolor="white")
fig.savefig(folder / "preview.png", dpi=95, facecolor="white")
plt.close(fig)
