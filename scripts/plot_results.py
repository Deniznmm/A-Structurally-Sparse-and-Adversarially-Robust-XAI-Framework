"""Draw the README charts from the results reported in the paper.

Reads the CSV files in results/ and writes two images to assets/:
    auc-comparison.png       mean AUC and standard deviation per model and dataset
    german-coefficients.png  largest SparseLR coefficients on German Credit

This script plots published results. It does not train the models.

Usage:
    pip install -r requirements.txt
    python scripts/plot_results.py
"""

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
ASSETS = ROOT / "assets"

BLUE, RED, GRAY = "#2a78d6", "#e34948", "#8f8e88"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e0"
HIGHLIGHT = "SparseLR"


def read_by_dataset(path):
    """Group the rows of a CSV file by its 'dataset' column, keeping file order."""
    groups = {}
    with open(path, newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            groups.setdefault(row["dataset"], []).append(row)
    return groups


def hide_spines(ax):
    for spine in ax.spines.values():
        spine.set_visible(False)


def save(fig, name):
    path = ASSETS / name
    fig.savefig(path, dpi=170, bbox_inches="tight", pad_inches=0.25)
    plt.close(fig)
    print(f"Saved {path.relative_to(ROOT)}")


def plot_auc(groups):
    fig, axes = plt.subplots(
        len(groups), 1, figsize=(9, 8.2), gridspec_kw={"hspace": 0.5}, facecolor="white"
    )
    for ax, (dataset, rows) in zip(axes, groups.items()):
        for i, row in enumerate(rows):
            mean, std = float(row["auc"]), float(row["auc_std"])
            main = row["model"] == HIGHLIGHT
            color = BLUE if main else GRAY
            ax.plot([mean - std, mean + std], [i, i], color=color, lw=2, zorder=2)
            ax.scatter(mean, i, s=120 if main else 80, color=color,
                       edgecolor="white", lw=1.5, zorder=3)
            ax.text(0.982, i, f"{row['auc']} ± {row['auc_std']}", va="center",
                    fontsize=10.5, color=INK, weight="bold" if main else "normal")
        ax.set_yticks(range(len(rows)), [row["model"] for row in rows], fontsize=11)
        ax.set_ylim(len(rows) - 0.4, -0.6)
        ax.set_xlim(0.66, 0.98)
        ax.set_title(dataset, loc="left", fontsize=12, weight="bold")
        ax.grid(axis="x", color=GRID, lw=0.8)
        ax.tick_params(length=0, labelcolor=MUTED)
        for label in ax.get_yticklabels():
            label.set_color(INK)
            if label.get_text() == HIGHLIGHT:
                label.set_weight("bold")
        hide_spines(ax)
    axes[-1].set_xlabel(
        "AUC, mean ± standard deviation over 5 folds (axis starts at 0.66)",
        fontsize=10, color=MUTED,
    )
    save(fig, "auc-comparison.png")


def plot_coefficients(rows, dataset):
    fig, ax = plt.subplots(figsize=(9, 6), facecolor="white")
    for i, row in enumerate(rows):
        weight = float(row["coefficient"])
        raises = weight > 0
        ax.barh(i, weight, height=0.62, color=RED if raises else BLUE)
        ax.text(weight + (0.012 if raises else -0.012), i,
                row["coefficient"].replace("-", "−"), va="center",
                ha="left" if raises else "right", fontsize=9.5)
    ax.set_yticks(range(len(rows)), [row["feature"] for row in rows], fontsize=10.5)
    ax.set_ylim(len(rows) - 0.4, -0.6)
    ax.set_xlim(-0.85, 0.45)
    ax.set_xticks([])
    ax.axvline(0, color=MUTED, lw=1)
    ax.tick_params(length=0)
    hide_spines(ax)
    ax.set_title(f"What the model learned on {dataset}", loc="left",
                 fontsize=13, weight="bold", pad=26)
    ax.text(-0.01, -1.0, "◀ lowers predicted risk", ha="right", color=INK, fontsize=10)
    ax.text(0.01, -1.0, "raises predicted risk ▶", ha="left", color=INK, fontsize=10)
    save(fig, "german-coefficients.png")


def main():
    ASSETS.mkdir(exist_ok=True)
    plot_auc(read_by_dataset(RESULTS / "cross_validation.csv"))
    coefficients = read_by_dataset(RESULTS / "sparselr_coefficients.csv")
    plot_coefficients(coefficients["German Credit"], "German Credit")


if __name__ == "__main__":
    main()
