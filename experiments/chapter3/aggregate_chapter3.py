import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


VARIANTS = ["w1", "w8", "w8_shuffled"]
LABELS = {"w1": "W=1", "w8": "W=8 ordonne", "w8_shuffled": "W=8 melange"}
METRICS = [
    "accuracy_balanced", "f1", "recall_tpr", "specificity_tnr",
    "false_alarm_rate", "training_time_seconds",
]


# Agrege les resultats NSL-KDD FlowTransformer et prepare les sorties du chapitre 3.
def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="results/chapter3")
    args = parser.parse_args()
    root = Path(args.input)
    rows = []
    for variant in VARIANTS:
        for path in sorted((root / variant).glob("seed_*/metrics.json")):
            rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"Aucun resultat dans {root}")

    frame = pd.DataFrame(rows)
    frame.to_csv(root / "all_runs.csv", index=False)
    summary = frame.groupby("variant")[METRICS].agg(["mean", "std"])
    summary.to_csv(root / "summary.csv")
    means = frame.groupby("variant")[METRICS].mean().reindex(VARIANTS)
    stds = frame.groupby("variant")[METRICS].std().reindex(VARIANTS).fillna(0)

    x = np.arange(len(VARIANTS))
    fig, axis = plt.subplots(figsize=(8, 4.5))
    for offset, metric, color, label in [
        (-0.18, "accuracy_balanced", "#2878B5", "Balanced accuracy"),
        (0.18, "f1", "#D9534F", "F1"),
    ]:
        axis.bar(
            x + offset, means[metric], width=0.36, yerr=stds[metric],
            capsize=4, color=color, label=label,
        )
    axis.set_xticks(x, [LABELS[v] for v in VARIANTS])
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Score moyen")
    axis.set_title("Ablation du contexte avec FlowTransformer")
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "context_ablation.png", dpi=200)
    plt.close(fig)

    matrices = {}
    for variant in VARIANTS:
        subset = frame[frame["variant"] == variant]
        if subset.empty:
            continue
        matrices[variant] = np.array([
            [subset["TN"].sum(), subset["FP"].sum()],
            [subset["FN"].sum(), subset["TP"].sum()],
        ])
    for variant, matrix in matrices.items():
        fig, axis = plt.subplots(figsize=(5, 4))
        image = axis.imshow(matrix, cmap="Blues")
        for row in range(2):
            for column in range(2):
                color = "#0B1F4D" if (row == 0 and column == 1) else "white"
                axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center", color=color, fontweight="bold")
        axis.set_xticks([0, 1], ["Normal", "Attaque"])
        axis.set_yticks([0, 1], ["Normal", "Attaque"])
        axis.set_xlabel("Prediction")
        axis.set_ylabel("Reel")
        axis.set_title(f"Matrice cumulee - {LABELS[variant]}")
        fig.colorbar(image, ax=axis)
        fig.tight_layout()
        fig.savefig(root / f"confusion_{variant}.png", dpi=200)
        plt.close(fig)

    print(summary)
    print(f"Resultats agreges dans: {root.resolve()}")


if __name__ == "__main__":
    main()
