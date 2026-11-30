from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).parent / "results"
OUT = ROOT / "report_plots"
OUT.mkdir(parents=True, exist_ok=True)


def load_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_summary(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def plot_accuracy_vs_decisions() -> None:
    data = load_summary(ROOT / "unet_pilot_v2_fair" / "summary.json")
    rows = {row["method"]: row for row in data["summary"]}
    methods = [
        ("logistic_ensemble_mean_cost", "Logistic ensemble"),
        ("unet_single_unet", "U-Net single"),
        ("unet_ensemble_mean_cost", "U-Net ensemble"),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    labels = [label for _, label in methods]
    accuracy = [
        rows[key]["unseen_cell_accuracy"] * 100 for key, _ in methods
    ]
    top1 = [
        rows[key]["branch_top1_accuracy"] * 100 for key, _ in methods
    ]
    regret = [rows[key]["mean_regret"] for key, _ in methods]
    x = np.arange(len(methods))
    width = 0.34
    axes[0].bar(x - width / 2, accuracy, width, label="Unseen cell accuracy")
    axes[0].bar(x + width / 2, top1, width, label="Branch top-1")
    axes[0].set_xticks(x, labels, rotation=12)
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Percent")
    axes[0].set_title("Map accuracy vs branch correctness")
    axes[0].legend(frameon=False)
    axes[1].bar(x, regret, color="#b65f46")
    axes[1].set_xticks(x, labels, rotation=12)
    axes[1].set_ylabel("Mean decision regret (cells)")
    axes[1].set_title("Downstream decision cost")
    axes[1].grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(OUT / "fig1_accuracy_vs_decision.png", dpi=220)
    plt.close(fig)


def plot_regret_cdf() -> None:
    rows = load_rows(ROOT / "unet_pilot_v2_fair" / "per_snapshot.csv")
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        grouped[row["method"]].append(float(row["regret_clipped"]))
    methods = [
        ("logistic_no_prediction", "Known map only"),
        ("logistic_ensemble_mean_cost", "Logistic ensemble"),
        ("unet_ensemble_mean_cost", "U-Net ensemble"),
    ]
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    for key, label in methods:
        values = np.sort(np.asarray(grouped[key]))
        y = np.arange(1, len(values) + 1) / len(values)
        ax.step(values, y, where="post", label=label)
    ax.set_xlabel("Decision regret (cells)")
    ax.set_ylabel("Empirical CDF")
    ax.set_ylim(0, 1.02)
    ax.set_title("Large errors matter even when average accuracy improves")
    ax.legend(frameon=False)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig2_regret_cdf.png", dpi=220)
    plt.close(fig)


def plot_gap_strata() -> None:
    rows = load_rows(ROOT / "reranker_pilot_v1" / "per_snapshot.csv")
    methods = {
        "no_prediction": "Known map only",
        "logistic_mean": "Logistic mean",
        "ranker": "Linear reranker",
    }
    bins = [(0.0, 2.0, "gap < 2"), (2.0, 5.0, "2 <= gap < 5"), (5.0, 1e9, "gap >= 5")]
    grouped = {key: [] for key in methods}
    for key in methods:
        for low, high, _ in bins:
            values = [
                float(row["regret_clipped"])
                for row in rows
                if row["method"] == key
                and low <= float(row["best_second_gap"]) < high
            ]
            grouped[key].append(float(np.mean(values)) if values else 0.0)
    x = np.arange(len(bins))
    width = 0.24
    fig, ax = plt.subplots(figsize=(8, 4.3))
    for offset, (key, label) in zip((-width, 0.0, width), methods.items()):
        ax.bar(x + offset, grouped[key], width, label=label)
    ax.set_xticks(x, [label for _, _, label in bins])
    ax.set_ylabel("Mean decision regret (cells)")
    ax.set_title("Branch difficulty, not average map accuracy, separates methods")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig3_gap_strata.png", dpi=220)
    plt.close(fig)


def plot_selector() -> None:
    data = load_summary(ROOT / "ensemble_selector_v2_gain" / "summary.json")
    rows = {row["method"]: row for row in data["summary"]}
    gain_method = next(
        method for method in rows if method.startswith("gain_gate_")
    )
    names = [
        ("no_prediction", "Known map"),
        ("logistic", "Logistic"),
        ("unet", "U-Net"),
        ("selector_tree_depth1", "Selector"),
        (gain_method, "Gain gate"),
    ]
    labels = [label for _, label in names]
    top1 = [rows[key]["branch_top1_accuracy"] * 100 for key, _ in names]
    regret = [rows[key]["mean_regret"] for key, _ in names]
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(9, 4.1))
    axes[0].bar(x, top1, color="#3f6f8c")
    axes[0].set_ylim(0, 100)
    axes[0].set_ylabel("Branch top-1 (%)")
    axes[0].set_xticks(x, labels, rotation=12)
    axes[0].set_title("Independent selector test")
    axes[1].bar(x, regret, color="#b65f46")
    axes[1].set_ylabel("Mean regret (cells)")
    axes[1].set_xticks(x, labels, rotation=12)
    axes[1].set_title("Regret on OOD maps")
    for ax in axes:
        ax.grid(axis="y", alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig4_selector_ood.png", dpi=220)
    plt.close(fig)


def plot_training_vs_test() -> None:
    history = load_summary(
        ROOT / "branch_rank_pilot_v2_hard" / "models" / "training_history.json"
    )
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for seed_data in history:
        rows = seed_data["history"]
        epochs = [row["epoch"] for row in rows]
        rank = [row["ranking"] for row in rows]
        ax.plot(epochs, rank, marker="o", label=f"seed {seed_data['seed']}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Branch ranking loss")
    ax.set_title("Training ranking loss falls while OOD ranking remains weak")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.grid(alpha=0.2)
    fig.tight_layout()
    fig.savefig(OUT / "fig5_ranking_overfit.png", dpi=220)
    plt.close(fig)


def main() -> None:
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.facecolor": "white",
        }
    )
    plot_accuracy_vs_decisions()
    plot_regret_cdf()
    plot_gap_strata()
    plot_selector()
    plot_training_vs_test()
    print(OUT)


if __name__ == "__main__":
    main()
