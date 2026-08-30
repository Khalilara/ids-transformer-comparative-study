"""Aggregate CICIDS-2017 temporal experiment results and generate figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIANTS = ["w1", "w8_ordered", "w8_shuffled"]
LABELS = {"w1": "W=1", "w8_ordered": "W=8 ordered", "w8_shuffled": "W=8 shuffled"}
METRICS = [
    "accuracy_balanced",
    "f1",
    "recall_tpr",
    "specificity_tnr",
    "false_alarm_rate",
    "training_time_seconds",
]


# Formate la synthese des variantes sous forme de tableau LaTeX.
def latex_table(summary: pd.DataFrame) -> str:
    lines = [
        "\\begin{tabular}{lrrrrr}",
        "\\toprule",
        "Variante & Balanced acc. & F1 & Rappel & Specificite & FAR \\\\",
        "\\midrule",
    ]
    for variant in VARIANTS:
        row = summary.loc[variant]
        values = []
        for metric in ["accuracy_balanced", "f1", "recall_tpr", "specificity_tnr", "false_alarm_rate"]:
            values.append(f"{row[(metric, 'mean')]:.4f} $\\pm$ {row[(metric, 'std')]:.4f}")
        lines.append(f"{LABELS[variant]} & " + " & ".join(values) + " \\\\")
    lines.extend(["\\bottomrule", "\\end{tabular}"])
    return "\n".join(lines)


# Compare visuellement les variantes sur balanced accuracy, F1 et rappel.
def plot_variant_comparison(root: Path, frame: pd.DataFrame) -> None:
    means = frame.groupby("variant")[METRICS].mean().reindex(VARIANTS)
    stds = frame.groupby("variant")[METRICS].std().reindex(VARIANTS).fillna(0)
    x = np.arange(len(VARIANTS))
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for offset, metric, color, label in [
        (-0.2, "accuracy_balanced", "#2878B5", "Balanced accuracy"),
        (0.0, "f1", "#D9534F", "F1 attack"),
        (0.2, "recall_tpr", "#5B8C5A", "Recall"),
    ]:
        axis.bar(
            x + offset,
            means[metric],
            width=0.2,
            yerr=stds[metric],
            capsize=4,
            color=color,
            label=label,
        )
    axis.set_xticks(x, [LABELS[v] for v in VARIANTS])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Mean score")
    axis.set_title("CICIDS-2017 temporal split: variant comparison")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(root / "figures" / "comparison_variants.png", dpi=300)
    plt.close(fig)


# Trace le taux de fausses alertes moyen de chaque variante.
def plot_false_alarm(root: Path, frame: pd.DataFrame) -> None:
    means = frame.groupby("variant")["false_alarm_rate"].mean().reindex(VARIANTS)
    fig, axis = plt.subplots(figsize=(7, 4))
    axis.bar([LABELS[v] for v in VARIANTS], means, color="#7B6D8D")
    axis.set_ylabel("False alarm rate")
    axis.set_title("False alarm rate on CICIDS-2017")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "figures" / "false_alarm_rate.png", dpi=300)
    plt.close(fig)


# Recharge les fichiers de rappel par famille produits par chaque graine.
def load_family_results(root: Path) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for variant in VARIANTS:
        for path in sorted((root / variant).glob("seed_*/family_metrics.csv")):
            frame = pd.read_csv(path)
            frame["variant"] = variant
            frame["seed"] = int(path.parent.name.replace("seed_", ""))
            rows.append(frame)
    if not rows:
        return pd.DataFrame()
    return pd.concat(rows, ignore_index=True)


# Genere les figures de rappel par famille et de gain W=8 par rapport a W=1.
def plot_family_recall(root: Path, family: pd.DataFrame) -> None:
    if family.empty:
        return
    pivot = family.groupby(["attack_family", "variant"])["recall"].mean().unstack()
    pivot = pivot.reindex(columns=VARIANTS).fillna(0)
    families = list(pivot.index)
    x = np.arange(len(families))
    fig, axis = plt.subplots(figsize=(10, 5))
    width = 0.25
    for offset, variant, color in [
        (-width, "w1", "#2878B5"),
        (0, "w8_ordered", "#D9534F"),
        (width, "w8_shuffled", "#5B8C5A"),
    ]:
        axis.bar(x + offset, pivot[variant], width=width, label=LABELS[variant], color=color)
    axis.set_xticks(x, families, rotation=25, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Recall")
    axis.set_title("Recall by attack family")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(root / "figures" / "recall_by_family.png", dpi=300)
    plt.close(fig)

    gain = pivot["w8_ordered"] - pivot["w1"]
    fig, axis = plt.subplots(figsize=(9, 4.5))
    colors = ["#5B8C5A" if value >= 0 else "#D9534F" for value in gain]
    axis.bar(gain.index, gain.values, color=colors)
    axis.axhline(0, color="black", linewidth=1)
    axis.set_xticklabels(gain.index, rotation=25, ha="right")
    axis.set_ylabel("Recall gain")
    axis.set_title("Recall gain: W=8 ordered - W=1")
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "figures" / "recall_gain.png", dpi=300)
    plt.close(fig)


# Additionne les matrices des graines pour obtenir une confusion cumulee par variante.
def plot_cumulative_confusions(root: Path, frame: pd.DataFrame) -> None:
    for variant in VARIANTS:
        subset = frame[frame["variant"] == variant]
        if subset.empty:
            continue
        matrix = np.array(
            [[subset["TN"].sum(), subset["FP"].sum()], [subset["FN"].sum(), subset["TP"].sum()]]
        )
        fig, axis = plt.subplots(figsize=(5, 4))
        image = axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                axis.text(column, row, f"{int(matrix[row, column]):,}", ha="center", va="center")
        axis.set_xticks([0, 1], ["Benign", "Attack"])
        axis.set_yticks([0, 1], ["Benign", "Attack"])
        axis.set_xlabel("Prediction")
        axis.set_ylabel("True label")
        axis.set_title(f"Cumulative confusion matrix - {LABELS[variant]}")
        fig.colorbar(image, ax=axis)
        fig.tight_layout()
        fig.savefig(root / "figures" / f"confusion_{variant}.png", dpi=300)
        plt.close(fig)


# Agrege tous les runs CICIDS et produit les CSV, tableaux LaTeX et figures finales.
def main() -> None:
    parser = argparse.ArgumentParser(description="Aggregate CICIDS-2017 results.")
    parser.add_argument("--input", default="results/chapter_cicids")
    args = parser.parse_args()
    root = Path(args.input)
    (root / "figures").mkdir(parents=True, exist_ok=True)

    rows = []
    for variant in VARIANTS:
        for path in sorted((root / variant).glob("seed_*/metrics.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"No metrics.json found in {root}")
    frame = pd.DataFrame(rows)
    frame.to_csv(root / "aggregated_results.csv", index=False)
    summary = frame.groupby("variant")[METRICS].agg(["mean", "std"]).reindex(VARIANTS)
    summary.to_csv(root / "summary.csv")
    (root / "latex_table.tex").write_text(latex_table(summary), encoding="utf-8")

    family = load_family_results(root)
    if not family.empty:
        family.to_csv(root / "family_results.csv", index=False)

    plot_variant_comparison(root, frame)
    plot_false_alarm(root, frame)
    plot_family_recall(root, family)
    plot_cumulative_confusions(root, frame)

    print(summary)
    print(f"Results aggregated in: {root.resolve()}")


if __name__ == "__main__":
    main()
