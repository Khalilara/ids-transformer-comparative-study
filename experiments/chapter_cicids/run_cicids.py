"""Run one FlowTransformer variant on the CICIDS-2017 temporal split."""

from __future__ import annotations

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

from framework.dataset_specification import DatasetSpecification
from framework.enumerations import CategoricalFormat, EvaluationDatasetSampling
from framework.flow_transformer import FlowTransformer
from framework.flow_transformer_parameters import FlowTransformerParameters
from implementations.classification_heads import LastTokenClassificationHead
from implementations.input_encodings import RecordLevelEmbed
from implementations.pre_processings import StandardPreProcessing
from implementations.transformers.basic_transformers import BasicTransformer


VARIANTS = ["w1", "w8_ordered", "w8_shuffled"]
META_COLUMNS = {"Timestamp", "Label", "attack_family", "source_file", "is_test"}
CATEGORICAL_COLUMNS = {
    "Source_Port",
    "Destination_Port",
    "Protocol",
    "Fwd_PSH_Flags",
    "Bwd_PSH_Flags",
    "Fwd_URG_Flags",
    "Bwd_URG_Flags",
    "FIN_Flag_Count",
    "SYN_Flag_Count",
    "RST_Flag_Count",
    "PSH_Flag_Count",
    "ACK_Flag_Count",
    "URG_Flag_Count",
    "CWE_Flag_Count",
    "ECE_Flag_Count",
}


# Recupere les chemins, la variante et les hyperparametres d'un run CICIDS.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="One CICIDS-2017 FlowTransformer run.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="results/chapter_cicids")
    parser.add_argument("--variant", required=True, choices=VARIANTS)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=None, help="Smoke test cap.")
    parser.add_argument("--max-test", type=int, default=None, help="Smoke test cap.")
    return parser.parse_args()


# Limite le nombre de lignes pour les tests rapides en gardant la repartition des labels.
def stratified_cap(frame: pd.DataFrame, max_rows: int | None, seed: int) -> pd.DataFrame:
    """Reduce a split for smoke tests while keeping attack labels when possible."""

    if max_rows is None or len(frame) <= max_rows:
        return frame
    fractions = frame["Label"].astype(str).value_counts(normalize=True)
    parts: list[pd.DataFrame] = []
    for label, group in frame.groupby(frame["Label"].astype(str), group_keys=False):
        n_rows = max(1, int(round(float(fractions[label]) * max_rows)))
        parts.append(group.sample(n=min(n_rows, len(group)), random_state=seed))
    capped = pd.concat(parts, ignore_index=True)
    if len(capped) > max_rows:
        capped = capped.sample(n=max_rows, random_state=seed)
    return capped


def load_split(
    train_path: str,
    test_path: str,
    max_train: int | None,
    max_test: int | None,
    seed: int,
) -> pd.DataFrame:
# Charge train/test, ajoute le marqueur de split et trie les flows par date.
    train = pd.read_csv(train_path, low_memory=False)
    test = pd.read_csv(test_path, low_memory=False)
    train = stratified_cap(train, max_train, seed)
    test = stratified_cap(test, max_test, seed)
    train["is_test"] = 1
    test["is_test"] = 0
    frame = pd.concat([train, test], ignore_index=True)
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame = frame.dropna(subset=["Timestamp", "Label"]).sort_values(
        "Timestamp", kind="mergesort"
    )
    return frame.reset_index(drop=True)


# Decrit au framework quelles colonnes sont des features, des categories et le label.
def dataset_specification(frame: pd.DataFrame) -> DatasetSpecification:
    feature_columns = [
        column
        for column in frame.columns
        if column not in META_COLUMNS and pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical = [column for column in feature_columns if column in CATEGORICAL_COLUMNS]
    return DatasetSpecification(
        include_fields=feature_columns,
        categorical_fields=categorical,
        class_column="Label",
        benign_label="BENIGN",
        test_column="is_test",
    )


# Convertit les fenetres en entrees separees par feature, format attendu par FlowTransformer.
def samplewise_to_featurewise(framework: FlowTransformer, windows: list[pd.DataFrame]) -> list[np.ndarray]:
    feature_columns_map: dict[str, str | list[str]] = {}
    sequence_length = len(windows[0])
    combined_df = pd.concat(windows)
    featurewise_x: list[np.ndarray] = []
    spec = framework.model_input_spec
    for feature in spec.feature_names:
        if feature in spec.numeric_feature_names or spec.categorical_format == CategoricalFormat.Integers:
            feature_columns_map[feature] = feature
        else:
            feature_columns_map[feature] = [
                column for column in windows[0].columns if str(column).startswith(feature)
            ]
    for feature in spec.feature_names:
        columns = feature_columns_map[feature]
        values = combined_df[columns].values
        values = np.array(
            [values[i : i + sequence_length] for i in range(0, len(values), sequence_length)]
        )
        featurewise_x.append(values)
    return featurewise_x


def predict_eval(
    framework: FlowTransformer,
    model: tf.keras.Model,
    ordered: bool,
    original_frame: pd.DataFrame,
    seed: int,
) -> pd.DataFrame:
# Reconstruit les fenetres de test pour produire scores, predictions et metadonnees.
    """Rebuild evaluation windows to compute per-family recalls."""

    rng = np.random.RandomState(seed)
    train_mask = framework.training_mask
    y_attack = ~(framework.y.astype(str) == str(framework.dataset_specification.benign_label))
    indices_train = np.argwhere(train_mask).reshape(-1)
    indices_test = np.argwhere(~train_mask).reshape(-1)
    window_size = framework.parameters.window_size
    windows: list[pd.DataFrame] = []
    if ordered:
        for index in indices_test:
            windows.append(framework.X.iloc[(index - window_size) + 1 : index + 1])
    else:
        context = rng.choice(indices_train, size=(len(indices_test), window_size), replace=True)
        context[:, -1] = indices_test
        for indices in context:
            windows.append(framework.X.iloc[indices])
    features = samplewise_to_featurewise(framework, windows)
    probabilities = model.predict(features, verbose=False).reshape(-1)
    predictions = probabilities >= 0.5
    metadata = original_frame.iloc[indices_test][["Timestamp", "Label", "attack_family", "source_file"]].copy()
    metadata["y_true_attack"] = y_attack[indices_test].astype(int)
    metadata["y_pred_attack"] = predictions.astype(int)
    metadata["score_attack"] = probabilities
    return metadata


# Calcule les indicateurs binaires principaux a partir des predictions attaque/benin.
def compute_metrics(predictions: pd.DataFrame) -> dict[str, float | int]:
    y_true = predictions["y_true_attack"].astype(bool).to_numpy()
    y_pred = predictions["y_pred_attack"].astype(bool).to_numpy()
    tp = int(np.count_nonzero(y_pred & y_true))
    fp = int(np.count_nonzero(y_pred & ~y_true))
    tn = int(np.count_nonzero(~y_pred & ~y_true))
    fn = int(np.count_nonzero(~y_pred & y_true))
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "accuracy_balanced": (recall + specificity) / 2,
        "f1": f1,
        "recall_tpr": recall,
        "specificity_tnr": specificity,
        "false_alarm_rate": fp / (fp + tn) if (fp + tn) else 0.0,
    }


# Mesure le rappel par famille d'attaque pour voir quelles attaques sont detectees.
def family_metrics(predictions: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    attacks = predictions[predictions["Label"] != "BENIGN"]
    for family, group in attacks.groupby("attack_family"):
        true_count = len(group)
        detected = int(group["y_pred_attack"].sum())
        rows.append(
            {
                "attack_family": family,
                "support": true_count,
                "recall": detected / true_count if true_count else 0.0,
            }
        )
    return pd.DataFrame(rows).sort_values("attack_family")


# Sauvegarde la matrice de confusion du run courant.
def save_run_figures(output: Path, metrics: dict[str, float | int]) -> None:
    matrix = np.array([[metrics["TN"], metrics["FP"]], [metrics["FN"], metrics["TP"]]])
    fig, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    for row in range(2):
        for column in range(2):
            axis.text(column, row, f"{int(matrix[row, column]):,}", ha="center", va="center")
    axis.set_xticks([0, 1], ["Benign", "Attack"])
    axis.set_yticks([0, 1], ["Benign", "Attack"])
    axis.set_xlabel("Prediction")
    axis.set_ylabel("True label")
    axis.set_title("CICIDS-2017 temporal test")
    fig.colorbar(image, ax=axis)
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=300)
    plt.close(fig)


# Execute toute l'experience CICIDS: donnees, modele, entrainement, evaluation, exports.
def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    tf.keras.utils.set_random_seed(args.seed)

    window_size = 1 if args.variant == "w1" else 8
    ordered = args.variant != "w8_shuffled"
    output = Path(args.output) / args.variant / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    print(f"[Initialisation] variant={args.variant} seed={args.seed} window={window_size}")
    print(f"[TensorFlow] GPU disponibles: {tf.config.list_physical_devices('GPU')}")

    dataset = load_split(args.train, args.test, args.max_train, args.max_test, args.seed)
    spec = dataset_specification(dataset)
    model_frame = dataset[spec.include_fields + ["Label", "is_test"]].copy()

    params = FlowTransformerParameters(window_size=window_size, mlp_layer_sizes=[128], mlp_dropout=0.1)
    params._train_ensure_flows_are_ordered_within_windows = ordered
    params._train_draw_sequential_windows = False
    framework = FlowTransformer(
        pre_processing=StandardPreProcessing(n_categorical_levels=32),
        input_encoding=RecordLevelEmbed(64),
        sequential_model=BasicTransformer(2, 128, n_heads=2),
        classification_head=LastTokenClassificationHead(),
        params=params,
        rs=np.random.RandomState(args.seed),
    )
    cache_path = Path(args.output) / "cache" / args.variant
    cache_path.mkdir(parents=True, exist_ok=True)
    framework.load_dataset(
        f"CICIDS2017-temporal-{args.variant}-seed{args.seed}-{len(dataset)}",
        model_frame,
        spec,
        cache_path=str(cache_path),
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

    train_history = pd.DataFrame(
        train_rows, columns=["loss", "binary_accuracy", "elapsed_train_seconds", "epoch"]
    )
    train_history.to_csv(output / "training_history.csv", index=False)
    eval_results.to_csv(output / "evaluation_history.csv", index=False)
    model.save_weights(output / "model.weights.h5")

    predictions = predict_eval(framework, model, ordered, dataset, args.seed)
    predictions.to_csv(output / "predictions.csv", index=False)
    family_frame = family_metrics(predictions)
    family_frame.to_csv(output / "family_metrics.csv", index=False)

    metrics = compute_metrics(predictions)
    metrics.update(
        {
            "dataset": "CICIDS-2017",
            "variant": args.variant,
            "seed": args.seed,
            "window_size": window_size,
            "ordered_context": ordered,
            "training_time_seconds": elapsed,
            "final_epoch": int(final_epoch),
            "model_parameters": int(model.count_params()),
            "train_rows": int((dataset["is_test"] == 1).sum()),
            "test_rows": int((dataset["is_test"] == 0).sum()),
            "feature_count": len(spec.include_fields),
            "tensorflow_version": tf.__version__,
        }
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(vars(args) | {"window_size": window_size, "ordered": ordered}, indent=2),
        encoding="utf-8",
    )
    save_run_figures(output, metrics)
    print(json.dumps(metrics, indent=2))
    print(f"Resultats enregistres dans: {output.resolve()}")


if __name__ == "__main__":
    main()
