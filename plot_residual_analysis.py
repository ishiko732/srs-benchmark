#!/usr/bin/env python3
"""Run python plot_residual_analysis.py to rebuild plots/residual from aggregate data."""

import json
from pathlib import Path
from statistics import fmean

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "plots" / "residual"
BLUE, ORANGE = "#00699c", "#b84614"

# Global booster validation summaries (calValLoss, alpha), ordered by fold.
# The per-user result files contain only pooled test metrics.
FOLDS = {
    (6, 4): (
        [0.29576, 0.293347, 0.29916, 0.296083, 0.302593],
        [1.057298, 1.06598, 1.030421, 1.031347, 1.052712],
    ),
    (6, 6): (
        [0.291911, 0.289837, 0.296382, 0.293107, 0.299369],
        [1.040597, 1.049285, 1.021884, 1.021123, 1.040323],
    ),
    (7, 4): (
        [0.283323, 0.27914, 0.28819, 0.2843, 0.292448],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    ),
    (7, 6): (
        [0.281947, 0.27769, 0.286586, 0.282738, 0.290838],
        [1.0, 1.0, 1.0, 1.0, 1.0],
    ),
}

# Fixed strategies from the D6 10k means.csv, group all.
# (alpha, 1day_ll for 9,997 users, 120_p5 in percent for 9,992 users)
SWEEP = [
    (0.0, 0.41068637714110107, 22.570676930379406),
    (0.25, 0.3808253214231574, 22.83229477909913),
    (0.5, 0.36046198592423995, 22.947988183511647),
    (0.75, 0.3474372781233999, 23.053342401960716),
    (1.025, 0.33974696188034514, 23.155935734079883),
    (1.1, 0.338659223289611, 23.182724075751953),
    (1.25, 0.33761822608004516, 23.222767522984107),
    (1.5, 0.3388845500818431, 23.26879380442665),
    (1.75, 0.34340397890006996, 23.274920606424622),
    (2.0, 0.3507212452822298, 23.24999155436425),
]


METRICS = ("LogLoss ↓", "RMSE ↓", "AUC ↑")
COHORT = "Per-user means   /   10,000 users   /   AUC defined for 9,959 users"


def user_means(version, depth):
    name = f"FSRS-{version}-xgboost_global-depth{depth}-short-secs-recency.jsonl"
    with (ROOT / "result" / name).open() as stream:
        rows = [json.loads(line) for line in stream]
    if len(rows) != 10000 or len({row["user"] for row in rows}) != 10000:
        raise ValueError(f"Expected 10,000 distinct users in {name}")
    metrics = [row["metrics"] for row in rows]
    auc = [m["AUC"] for m in metrics if m["AUC"] is not None]
    if len(auc) != 9959:
        raise ValueError(f"Unexpected AUC coverage in {name}")
    return (
        fmean(m["LogLoss"] for m in metrics),
        fmean(m["RMSE"] for m in metrics),
        fmean(auc),
    )


def figure(title, subtitle, panels=1):
    fig, axes = plt.subplots(1, panels, figsize=(12, 5.8))
    fig.subplots_adjust(left=0.095, right=0.905, top=0.73, bottom=0.17, wspace=0.4)
    fig.text(0.055, 0.89, title, weight="bold", size=19)
    fig.text(0.055, 0.82, subtitle, color="#506477")
    for ax in fig.axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3eaf0")
    return fig, axes


def dual_axis(ax, x, left, right, names):
    twin = ax.twinx()
    for axis, values, name, color, style in zip(
        (ax, twin), (left, right), names, (BLUE, ORANGE), ("o-", "s--")
    ):
        axis.plot(x, values, style, color=color, lw=2.5, ms=7)
        axis.tick_params(axis="y", colors=color)
        axis.set_ylabel(name, color=color, labelpad=12, weight="bold")
        axis.margins(y=0.25, x=0.085)
    return twin


def highlight(ax, x, y, label, color, above=False, dx=0):
    ax.scatter(x, y, s=190, color=color, alpha=0.18)
    ax.annotate(
        label,
        (x, y),
        xytext=(dx, 16 if above else -25),
        textcoords="offset points",
        ha="center",
        color=color,
        weight="bold",
    )


def plot_depth(means):
    depths = range(3, 9)
    fig, axes = figure(
        "FSRS-7 + XGBoost gains shrink as trees grow deeper",
        COHORT,
        3,
    )
    fig.subplots_adjust(left=0.075, right=0.97, top=0.70, bottom=0.23)
    for ax, title, values, value in zip(
        axes, METRICS, zip(*(means[7, d] for d in depths)), means[7, 6]
    ):
        ax.set_title(title, weight="bold", pad=12)
        ax.set_xticks(depths)
        ax.set_xlabel("Tree depth", labelpad=10)
        ax.plot(depths, values, "o-", color=BLUE, lw=2.5, ms=6)
        ax.axvspan(5.8, 6.2, color=ORANGE, alpha=0.08)
        ax.scatter(6, value, color=ORANGE, zorder=3)
        highlight(
            ax, 6, value, f"D6   {value:.6f}", ORANGE, values[0] > values[-1], dx=32
        )
    fig.text(
        0.5,
        0.05,
        "Depth 6 balances accuracy and model size. Depths 7 and 8 offer smaller additional gains.",
        ha="center",
        color="#506477",
    )
    fig.savefig(OUTPUT / "depth-scaling.png")


def plot_alpha():
    alpha, loss, precision = zip(*SWEEP)
    fig, ax = figure(
        "Prediction and ranking favor different residual strengths",
        "FSRS-7 D6   /   Cross-day loss (9,997 users) and 20-card windows (9,992 users)",
    )
    right = dual_axis(ax, alpha, loss, precision, ("Cross-day LogLoss", "P@5 (%)"))
    ax.set_xlabel("Residual strength (α)", labelpad=12)
    low = alpha[loss.index(min(loss))]
    high = alpha[precision.index(max(precision))]
    highlight(ax, low, min(loss), f"Min at α = {low}   ·   {min(loss):.6f}", BLUE)
    highlight(
        right,
        high,
        max(precision),
        f"Max at α = {high}   ·   {max(precision):.4f}%",
        ORANGE,
        True,
    )
    fig.savefig(OUTPUT / "alpha-separation.png")


def plot_folds(means):
    fig, axes = figure(
        "Five chronological folds and full-cohort prediction metrics",
        COHORT,
        3,
    )
    axes[0].get_gridspec().set_width_ratios([1, 1, 1.55])
    fig.subplots_adjust(left=0.07, right=0.98, top=0.70, bottom=0.24, wspace=0.33)
    axes[2].axis("off")
    colors = (BLUE, ORANGE, "#168473", "#7755ab")
    for i, ((version, depth), curves) in enumerate(FOLDS.items()):
        color = colors[i]
        for ax, values in zip(axes[:2], curves):
            ax.plot(
                values,
                ("o-", "s--", "o-", "x--")[i],
                color=color,
                lw=2,
                ms=7,
                mfc="white",
                label=f"FSRS-{version} D{depth}",
            )
            ax.set_xticks(range(5), [f"fold_{j}" for j in range(5)], fontsize=9)
    table = axes[2].table(
        cellText=[
            [f"FSRS-{v} D{d}", *(f"{x:.6f}" for x in means[v, d])] for v, d in FOLDS
        ],
        colLabels=["Model", *METRICS],
        cellLoc="center",
        colWidths=[0.28, 0.24, 0.24, 0.24],
        bbox=[0, 0.07, 1, 0.9],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#e4edf5" if row == 0 else "#f2f6fa" if row % 2 else "white")
        if not row or not col:
            cell.set_text_props(
                weight="bold", color=colors[row - 1] if row else "#162f46"
            )
    for ax, title in zip(
        axes, ("Validation LogLoss", "Applied α", "Full-cohort means")
    ):
        ax.set_title(title, weight="bold", pad=12)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.09),
        ncol=4,
        frameon=False,
    )
    fig.text(
        0.5,
        0.045,
        "Both FSRS-7 series overlap at α = 1.00 in all five folds.",
        ha="center",
        color="#506477",
    )
    fig.savefig(OUTPUT / "five-fold.png")


if __name__ == "__main__":
    plt.rcParams.update(
        {
            "savefig.dpi": 300,
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.left": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#bac9d5",
            "text.color": "#162f46",
            "xtick.color": "#526379",
            "ytick.color": "#526379",
            "xtick.major.size": 0,
            "ytick.major.size": 0,
        }
    )
    OUTPUT.mkdir(parents=True, exist_ok=True)
    means = {key: user_means(*key) for key in [*FOLDS, (7, 3), (7, 5), (7, 7), (7, 8)]}
    plot_folds(means)
    plot_depth(means)
    plot_alpha()
