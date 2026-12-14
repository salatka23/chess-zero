"""Export an hour-three snapshot using only completed training iterations."""

import csv
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, PercentFormatter

folder = Path(__file__).resolve().parent
meta = json.loads((folder / "started.json").read_text())
cfg = meta["settings"]
limit = int(sys.argv[1]) if len(sys.argv) > 1 else 60
rows = [json.loads(line) for line in (folder / "metrics.jsonl").read_text().splitlines() if line.strip()]
if limit < 60:
    rows = [r for r in rows if r["elapsed_s"] <= limit * 60]
n = len(rows)
assert n and [r["iteration"] for r in rows] == list(
    range(meta["start_iteration"] + 1, meta["start_iteration"] + n + 1)
)
table = []
for i, r in enumerate(rows, 1):
    f = r["fresh"]
    table.append(
        {
            "iteration": r["iteration"],
            "elapsed_seconds": r["elapsed_s"],
            "cumulative_games": i * cfg["games"],
            "cumulative_updates": i * cfg["steps"],
            "policy_loss": r["policy_loss"],
            "value_loss": r["value_loss"],
            "total_loss": r["policy_loss"] + r["value_loss"],
            "fresh_policy": f["policy_loss"],
            "fresh_legal_policy": f["legal_policy_loss"],
            "fresh_value": f["value_loss"],
            "draw_mse": f["draw_mse"],
            "raw_legal_pct": 100 * f["raw_legal"] / f["positions"],
            "sample_count": f["positions"],
            "raw_legal_count": f["raw_legal"],
            "positions": r["positions"],
            "evaluations": r["evaluations"],
            "replay": r["replay"],
        }
    )
with (folder / "loss.csv").open("w", newline="", encoding="utf-8") as file:
    writer = csv.DictWriter(file, fieldnames=table[0].keys())
    writer.writeheader()
    writer.writerows(table)

data = {k: np.array([entry[k] for entry in table]) for k in table[0]}
assert all(np.isfinite(v).all() for v in data.values()) and (np.diff(data["elapsed_seconds"]) > 0).all()
span = min(10, max(1, n // 2))
measure = [
    "policy_loss",
    "value_loss",
    "total_loss",
    "fresh_value",
    "draw_mse",
    "raw_legal_pct",
    "fresh_policy",
    "fresh_legal_policy",
]


def avg(idx):
    return {k: float(data[k][idx].mean()) for k in measure}


report = {
    "start_iteration": meta["start_iteration"],
    "end_iteration": rows[-1]["iteration"],
    "elapsed_s": rows[-1]["elapsed_s"],
    "iterations": n,
    "games": n * cfg["games"],
    "steps": n * cfg["steps"],
    "replay": rows[-1]["replay"],
    "compare_window": span,
    "first": avg(slice(span)),
    "last": avg(slice(-span, None)),
    "all": avg(slice(None)),
    "latest": avg(slice(-1, None)),
    **{
        k: sum(r[k] for r in rows)
        for k in ("positions", "evaluations", "white_wins", "black_wins", "draws", "ply_limit_draws")
    },
}
(folder / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
print(json.dumps(report))

display_rows = [
    [
        r["iteration"],
        round(r["elapsed_seconds"], 3),
        *(
            round(r[k], 8)
            for k in (
                "policy_loss",
                "value_loss",
                "raw_legal_pct",
                "fresh_legal_policy",
                "fresh_value",
                "draw_mse",
            )
        ),
    ]
    for r in table
]
page = (folder / "template.html").read_text(encoding="utf-8")
page = page.replace("MINUTE_LABEL", str(limit)).replace(
    "DATA_ARRAY", json.dumps(display_rows, separators=(",", ":"))
)
(folder / "loss.html").write_text(page, encoding="utf-8")
blue, teal, purple, orange, muted = "#225baa", "#047968", "#8548a3", "#ba5217", "#516379"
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
mins = data["elapsed_seconds"] / 60
window = min(n, 5)


def draw(ax, key, color, legend=None):
    y = data[key]
    s = np.convolve(y, np.ones(window) / window, "valid")
    ax.plot(mins, y, color=color, lw=1.1, alpha=0.36)
    ax.plot(mins[window - 1 :], s, color=color, lw=2.3, label=legend)
    ax.scatter(mins[-1], s[-1], s=32, c=color, zorder=3, edgecolor="white", linewidth=0.9)


def export(name, title, series):
    fig, axes = plt.subplots(len(series), 1, figsize=(11.5, 9), sharex=True)
    fig.subplots_adjust(left=0.093, right=0.963, top=0.81, bottom=0.092, hspace=0.71)
    ink = "#182a3e"
    fig.text(0.035, 0.939, title, color=ink, fontsize=21, weight="bold")
    fig.text(
        0.036,
        0.90,
        f"Hour 3    •    FP32    •    {cfg['simulations']} simulations per move    •    {n * cfg['games']:,} games    •    {n * cfg['steps']:,} SGD updates",
        color=muted,
        fontsize=11.5,
    )
    fig.text(
        0.036,
        0.861,
        f"Thin lines show each iteration. Bold lines show the trailing {window}-iteration mean. Each panel uses its own scale.",
        color=muted,
        fontsize=10.5,
    )
    for ax, (key, label, info, col) in zip(axes, series, strict=True):
        ax.tick_params(axis="both", colors=muted, length=0, pad=7, labelsize=10)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dce4ec", linewidth=0.9)
        ax.grid(axis="x", color="#ecf1f5", linewidth=0.7)
        ax.set_title(label, loc="left", pad=12, weight="bold", fontsize=13, color=ink)
        ax.set_title(info, loc="right", pad=12, fontsize=10.5, color=muted)
        if key == "fresh_value":
            draw(ax, key, col, "Model")
            draw(ax, "draw_mse", orange, "Always predict a draw")
            ax.legend(frameon=False, loc="upper right", fontsize=9, ncol=2)
        else:
            draw(ax, key, col)
        if key == "raw_legal_pct":
            ax.yaxis.set_major_formatter(PercentFormatter(100))
            ax.set_ylim(-2, 105)
        else:
            ax.margins(y=0.16)
    axes[-1].set_xlim(0, max(limit, mins[-1]) * 1.012)
    tick = 2 if limit == 10 else 5 if limit <= 30 else 10
    axes[-1].set_xticks(range(0, limit + 1, tick))
    axes[-1].set_xlabel("Minutes since the start of hour 3", color=muted, labelpad=10)
    fig.savefig(folder / f"{name}.png", dpi=165, facecolor="white")
    if "--preview" not in sys.argv:
        (folder / f"{name}-{limit}min.png").write_bytes((folder / f"{name}.png").read_bytes())
    plt.close(fig)


export(
    "loss",
    "Chess Zero    /    Training loss",
    [
        ("total_loss", "Total loss", "Full policy loss + value loss", blue),
        ("policy_loss", "Policy loss", "Cross-entropy over 4,672 outputs", teal),
        ("value_loss", "Value loss", "Mean squared error", purple),
    ],
)
export(
    "fresh",
    "Chess Zero    /    New positions before each update",
    [
        ("raw_legal_pct", "Legal first choice", "Highest raw logit, before move filtering", teal),
        ("fresh_legal_policy", "Legal move ranking", "Cross-entropy within legal moves", blue),
        ("fresh_value", "Value error", "Mean squared error", purple),
    ],
)
