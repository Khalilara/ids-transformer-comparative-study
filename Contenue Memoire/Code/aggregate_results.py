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
    "precision",
    "recall_tpr",
    "specificity_tnr",
    "false_alarm_rate",
    "f1",
]


# Agrege les sorties des 5 graines et produit les tableaux/figures de synthese.
def main() -> None:
    parser = argparse.ArgumentParser(description="Agrege les executions du chapitre 2.")
    parser.add_argument("--input", default="results/chapter2")
    args = parser.parse_args()
    root = Path(args.input)

    rows = []
    for path in sorted(root.glob("seed_*/metrics.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        raise SystemExit(f"Aucun fichier seed_*/metrics.json dans {root}")

    frame = pd.DataFrame(rows)
    frame.to_csv(root / "all_seeds.csv", index=False)
    summary = frame[METRICS].agg(["mean", "std"]).T
    summary.to_csv(root / "summary.csv")

    labels = [
        "Accuracy", "Balanced acc.", "Precision", "Recall",
        "Specificity", "FAR", "F1",
    ]
    fig, axis = plt.subplots(figsize=(9, 4.5))
    bars = axis.bar(
        labels,
        summary["mean"],
        yerr=summary["std"].fillna(0),
        capsize=4,
        color="#2878B5",
    )
    axis.bar_label(bars, labels=[f"{value:.3f}" for value in summary["mean"]], padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Moyenne sur les graines")
    axis.set_title("Reproduction Liu-Wu sur NSL-KDD")
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(root / "summary_metrics.png", dpi=200)
    plt.close(fig)

    matrices = []
    for path in sorted(root.glob("seed_*/confusion_matrix.csv")):
        matrices.append(pd.read_csv(path, index_col=0).to_numpy())
    if matrices:
        total_matrix = np.sum(matrices, axis=0)
        pd.DataFrame(
            total_matrix,
            index=["reel_normal", "reel_attaque"],
            columns=["predit_normal", "predit_attaque"],
        ).to_csv(root / "aggregate_confusion_matrix.csv")
        fig, axis = plt.subplots(figsize=(5, 4))
        ConfusionMatrixDisplay(
            total_matrix, display_labels=["Normal", "Attaque"]
        ).plot(cmap="Blues", colorbar=False, values_format="d", ax=axis)
        axis.set_title("Matrice de confusion cumulee - 5 graines")
        fig.tight_layout()
        fig.savefig(root / "aggregate_confusion_matrix.png", dpi=200)
        plt.close(fig)

    print(summary)
    print(f"Resultats agreges dans: {root.resolve()}")


if __name__ == "__main__":
    main()
