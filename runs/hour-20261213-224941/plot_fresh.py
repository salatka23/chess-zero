"""Compare the three models on the same samples of newly played positions."""

import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

folder = Path(__file__).resolve().parent
rows = [json.loads(line) for line in (folder / "fresh_eval.jsonl").read_text().splitlines() if line]
minutes = np.array([r["elapsed_s"] for r in rows]) / 60
counts = np.array([r["sample"] for r in rows])
assert (np.diff(minutes) > 0).all() and (counts > 0).all()

models = {
    "before_run": ("Starting checkpoint", "#78879b"),
    "before_update": ("Before training on sample", "#2459a7"),
    "after_update": ("After training on sample", "#077d72"),
}
stats = {
    "batches": len(rows),
    "positions": int(counts.sum()),
    "predict_draw_mse": float(np.average([r["predict_draw_mse"] for r in rows], weights=counts)),
}
for key in models:
    stats[key] = {
        metric: float(np.average([r[key][metric] for r in rows], weights=counts))
        for metric in ("mse", "policy_ce", "policy_kl")
    }
(folder / "fresh_summary.json").write_text(json.dumps(stats, indent=2, allow_nan=False) + "\n")
print(json.dumps(stats))

ink, muted = "#17283c", "#516379"
fig, axes = plt.subplots(2, 1, figsize=(11.5, 7.6), sharex=True)
fig.subplots_adjust(left=0.081, right=0.963, top=0.80, bottom=0.13, hspace=0.56)
fig.text(0.035, 0.932, "Predictions on new self-play positions", fontsize=21, weight="bold", color=ink)
fig.text(
    0.036,
    0.882,
    f"{len(rows)} batches    •    {counts.sum():,} positions    •    Lower is better for both metrics",
    color=muted,
    fontsize=11.5,
)
for ax, (metric, label) in zip(
    axes, [("mse", "Value error (MSE)"), ("policy_kl", "Policy error (KL divergence in nats)")]
):
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color="#dce4ec", linewidth=0.9)
    ax.grid(axis="x", color="#ecf1f5", linewidth=0.7)
    ax.tick_params(axis="both", colors=muted, length=0, pad=6)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_title(label, fontsize=13, weight="bold", loc="left", color=ink, pad=12)
    for key, (name, color) in models.items():
        ax.plot(
            minutes,
            [r[key][metric] for r in rows],
            color=color,
            lw=2,
            marker="o",
            markersize=3.5,
            label=name,
        )
    if metric == "mse":
        ax.plot(
            minutes,
            [r["predict_draw_mse"] for r in rows],
            color="#ad531f",
            linestyle="--",
            lw=1.8,
            label="Always predict draw",
        )
    ax.set_ylim(bottom=0)
    ax.legend(
        loc="upper left",
        bbox_to_anchor=(0, -0.15),
        borderaxespad=0,
        frameon=False,
        ncol=4,
        fontsize=10,
        labelcolor=ink,
        columnspacing=1.5,
    )
axes[0].tick_params(labelbottom=True)
axes[-1].set_xlabel("Minutes since training started", labelpad=35, color=muted)
fig.savefig(folder / "fresh.png", dpi=160, facecolor="white")
plt.close(fig)
