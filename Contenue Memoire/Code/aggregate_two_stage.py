import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay


METRICS = [
    "accuracy",
    "balanced_accuracy",
    "macro_f1",
    "weighted_f1",
    "macro_precision",
    "macro_recall",
]

FAMILY_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]


# Regroupe les variantes deux etapes, calcule les moyennes et genere les matrices cumulees.
def main() -> None:
    parser = argparse.ArgumentParser(description="Agrege les experiences deux etapes du chapitre 2.")
    parser.add_argument("--input", default="results/chapter2_two_stage")
    args = parser.parse_args()
    root = Path(args.input)

    rows = []
    for path in sorted(root.glob("*/seed_*/metrics.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"Aucun fichier */seed_*/metrics.json dans {root}")

    frame = pd.DataFrame(rows)
    frame.to_csv(root / "all_two_stage_runs.csv", index=False)
    summary = frame.groupby("variant")[METRICS].agg(["mean", "std"])
    summary.to_csv(root / "summary_two_stage.csv")

    plot_frame = frame.groupby("variant")[["macro_f1", "balanced_accuracy", "weighted_f1"]].agg(["mean", "std"])
    variants = plot_frame.index.tolist()
    x = np.arange(len(variants))
    width = 0.24
    fig, axis = plt.subplots(figsize=(9, 4.5))
    for idx, (metric, label) in enumerate(
        [("macro_f1", "Macro F1"), ("balanced_accuracy", "Balanced acc."), ("weighted_f1", "Weighted F1")]
    ):
        means = plot_frame[(metric, "mean")]
        stds = plot_frame[(metric, "std")].fillna(0)
        axis.bar(x + (idx - 1) * width, means, width, yerr=stds, capsize=4, label=label)
    axis.set_xticks(x)
    axis.set_xticklabels(variants)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Moyenne sur les graines")
    axis.set_title("Ablation deux etapes Liu-Wu")
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(root / "two_stage_ablation_summary.png", dpi=200)
    plt.close(fig)

    for variant in variants:
        matrices = []
        for path in sorted((root / variant).glob("seed_*/confusion_matrix_family.csv")):
            matrices.append(pd.read_csv(path, index_col=0).to_numpy())
        if not matrices:
            continue
        total = np.sum(matrices, axis=0)
        pd.DataFrame(total, index=FAMILY_NAMES, columns=FAMILY_NAMES).to_csv(
            root / f"{variant}_aggregate_confusion_family.csv"
        )
        fig, axis = plt.subplots(figsize=(6, 5))
        ConfusionMatrixDisplay(total, display_labels=FAMILY_NAMES).plot(
            cmap="Blues", colorbar=False, values_format="d", ax=axis
        )
        axis.set_title(f"Matrice multiclasse cumulee - {variant}")
        fig.tight_layout()
        fig.savefig(root / f"{variant}_aggregate_confusion_family.png", dpi=200)
        plt.close(fig)

    print(summary)
    print(f"Resultats agreges dans: {root.resolve()}")


if __name__ == "__main__":
    main()
