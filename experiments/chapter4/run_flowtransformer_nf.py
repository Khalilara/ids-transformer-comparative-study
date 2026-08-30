import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FLOWTRANSFORMER_ROOT = PROJECT_ROOT / "Contenue Memoire" / "ch3_flowtransformer"
sys.path.insert(0, str(FLOWTRANSFORMER_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from framework.dataset_specification import DatasetSpecification, NamedDatasetSpecifications
from framework.enumerations import EvaluationDatasetSampling
from framework.flow_transformer import FlowTransformer
from framework.flow_transformer_parameters import FlowTransformerParameters
from implementations.classification_heads import LastTokenClassificationHead
from implementations.input_encodings import RecordLevelEmbed
from implementations.pre_processings import StandardPreProcessing
from implementations.transformers.basic_transformers import BasicTransformer


VARIANTS = ["w1", "w8", "w8_shuffled"]


# Lit les paramètres du run FlowTransformer sur NF-CSE-CIC-IDS2018-v2.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="FlowTransformer sur NF-CSE-CIC-IDS2018-v2 prepare pour le chapitre 4."
    )
    parser.add_argument("--data", required=True, help="CSV prepare contenant is_test en derniere colonne.")
    parser.add_argument("--output", default="results/chapter4_flowtransformer")
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-rows", type=int, default=None, help="Smoke test uniquement.")
    return parser.parse_args()


# Décrit à FlowTransformer quelles colonnes sont des features, le label et le split.
def dataset_specification() -> DatasetSpecification:
    base = NamedDatasetSpecifications.unified_flow_format
    return DatasetSpecification(
        include_fields=base.include_fields,
        categorical_fields=base.categorical_fields,
        class_column=base.class_column,
        benign_label=base.benign_label,
        test_column="is_test",
    )


# Charge le sous-ensemble NF préparé, nettoie les valeurs numériques et conserve train/test.
def load_prepared_frame(path: str, max_rows: int | None) -> pd.DataFrame:
    frame = pd.read_csv(path)
    if "is_test" not in frame.columns:
        raise ValueError("Le CSV doit contenir une colonne is_test.")
    if max_rows and max_rows < len(frame):
        strata = frame["is_test"].astype(str) + "_" + frame["Attack"].astype(str)
        if strata.value_counts().min() >= 2:
            frame = (
                frame.groupby(strata, group_keys=False)
                .apply(
                    lambda group: group.sample(
                        max(1, round(len(group) / len(frame) * max_rows)),
                        random_state=42,
                    )
                )
                .sample(frac=1.0, random_state=42)
                .head(max_rows)
                .reset_index(drop=True)
            )
        else:
            frame = frame.sample(n=max_rows, random_state=42).reset_index(drop=True)

    spec = dataset_specification()
    frame[spec.include_fields] = (
        frame[spec.include_fields]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
        .clip(lower=0)
    )
    counts = frame["is_test"].value_counts().to_dict()
    if len(counts) < 2:
        raise ValueError(
            "Le jeu charge doit contenir a la fois train et test. "
            f"Distribution is_test={counts}"
        )
    columns = [column for column in frame.columns if column != "is_test"] + ["is_test"]
    return frame[columns]


# Sauvegarde les courbes d'entraînement et la matrice de confusion du run NF.
def save_figures(output: Path, train_results: pd.DataFrame, eval_results: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    if not train_results.empty:
        epoch_loss = train_results.groupby("epoch")["loss"].mean()
        axes[0].plot(epoch_loss.index, epoch_loss.values)
    axes[0].set(xlabel="Epoque", ylabel="Perte moyenne", title="Entrainement")
    axes[0].grid(alpha=0.25)
    if not eval_results.empty:
        axes[1].plot(eval_results["epoch"], eval_results["f1"], marker="o", label="F1")
        axes[1].plot(eval_results["epoch"], eval_results["bal_acc"], marker="o", label="Balanced accuracy")
    axes[1].set(xlabel="Epoque", ylabel="Score", ylim=(0, 1), title="Evaluation")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=200)
    plt.close(fig)

    final = eval_results.iloc[-1]
    matrix = np.array([[int(final["TN"]), int(final["FP"])],
                       [int(final["FN"]), int(final["TP"])]])
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{matrix[row, column]:,}", ha="center", va="center")
    axis.set_xticks([0, 1], ["Benin", "Attaque"])
    axis.set_yticks([0, 1], ["Benin", "Attaque"])
    axis.set_xlabel("Prediction")
    axis.set_ylabel("Reel")
    axis.set_title("Matrice de confusion - NF-CSE-CIC-IDS2018-v2")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=200)
    plt.close(fig)


# Orchestration d'un run NF : variante W, construction FlowTransformer, entraînement et exports.
def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    window_size = 1 if args.variant == "w1" else 8
    ordered = args.variant != "w8_shuffled"
    output = Path(args.output) / args.variant / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    print(
        f"[Initialisation] variant={args.variant} seed={args.seed} "
        f"window={window_size} ordered={ordered}",
        flush=True,
    )
    print(f"[TensorFlow] GPU disponibles: {tf.config.list_physical_devices('GPU')}", flush=True)

    dataset = load_prepared_frame(args.data, args.max_rows)
    parameters = FlowTransformerParameters(
        window_size=window_size,
        mlp_layer_sizes=[128],
        mlp_dropout=0.1,
    )
    parameters._train_ensure_flows_are_ordered_within_windows = ordered
    parameters._train_draw_sequential_windows = False
    framework = FlowTransformer(
        pre_processing=StandardPreProcessing(n_categorical_levels=32),
        input_encoding=RecordLevelEmbed(64),
        sequential_model=BasicTransformer(2, 128, n_heads=2),
        classification_head=LastTokenClassificationHead(),
        params=parameters,
        rs=np.random.RandomState(args.seed),
    )
    dataset_name = (
        f"NF-CSE-CIC-IDS2018-v2-prepared-{args.variant}-"
        f"w{window_size}-{len(dataset)}-seed{args.seed}"
    )
    framework.load_dataset(
        dataset_name,
        dataset,
        dataset_specification(),
        cache_path=str(Path(args.output) / "cache" / args.variant),
        evaluation_dataset_sampling=EvaluationDatasetSampling.FilterColumn,
        evaluation_percent=0.0,
    )
    model = framework.build_model()
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=["binary_accuracy"],
        jit_compile=False,
    )

    started = time.perf_counter()
    train_rows, eval_results, final_epoch = framework.evaluate(
        model,
        batch_size=args.batch_size,
        epochs=args.epochs,
        steps_per_epoch=args.steps_per_epoch,
        early_stopping_patience=args.patience,
        evaluation_windows_ordered=ordered,
    )
    elapsed = time.perf_counter() - started
    train_results = pd.DataFrame(
        train_rows,
        columns=["loss", "binary_accuracy", "elapsed_train_seconds", "epoch"],
    )
    train_results.to_csv(output / "train_history.csv", index=False)
    eval_results.to_csv(output / "evaluation_history.csv", index=False)
    model.save_weights(output / "model.weights.h5")

    final = eval_results.iloc[-1]
    metrics = {
        "dataset": "NF-CSE-CIC-IDS2018-v2",
        "variant": args.variant,
        "seed": args.seed,
        "window_size": window_size,
        "ordered_context": ordered,
        "accuracy_balanced": float(final["bal_acc"]),
        "f1": float(final["f1"]),
        "recall_tpr": float(final["TP"] / (final["TP"] + final["FN"])),
        "specificity_tnr": float(final["TN"] / (final["TN"] + final["FP"])),
        "false_alarm_rate": float(final["FP"] / (final["FP"] + final["TN"])),
        "TP": int(final["TP"]),
        "FP": int(final["FP"]),
        "TN": int(final["TN"]),
        "FN": int(final["FN"]),
        "training_time_seconds": elapsed,
        "final_epoch": int(final_epoch),
        "model_parameters": int(model.count_params()),
        "tensorflow_version": tf.__version__,
        "tensorflow_gpus": [device.name for device in tf.config.list_physical_devices("GPU")],
        "data": str(args.data),
        "rows_loaded": int(len(dataset)),
    }
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(vars(args) | {"window_size": window_size, "ordered": ordered}, indent=2),
        encoding="utf-8",
    )
    save_figures(output, train_results, eval_results)
    print(json.dumps(metrics, indent=2))
    print(f"Resultats enregistres dans: {output.resolve()}")


if __name__ == "__main__":
    main()
