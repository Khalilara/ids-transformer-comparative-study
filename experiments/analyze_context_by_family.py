import argparse
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FLOWTRANSFORMER_ROOT = PROJECT_ROOT / "Contenue Memoire" / "ch3_flowtransformer"
sys.path.insert(0, str(FLOWTRANSFORMER_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf

from framework.dataset_specification import DatasetSpecification, NamedDatasetSpecifications
from framework.enumerations import CategoricalFormat, EvaluationDatasetSampling
from framework.flow_transformer import FlowTransformer
from framework.flow_transformer_parameters import FlowTransformerParameters
from implementations.classification_heads import LastTokenClassificationHead
from implementations.input_encodings import RecordLevelEmbed
from implementations.pre_processings import StandardPreProcessing
from implementations.transformers.basic_transformers import BasicTransformer


VARIANTS = ["w1", "w8", "w8_shuffled"]
LABELS = {"w1": "W=1", "w8": "W=8 ordonne", "w8_shuffled": "W=8 melange"}
SEEDS = [42, 43, 44, 45, 46]

NSL_ATTACK_FAMILY = {
    "back": "DoS", "land": "DoS", "neptune": "DoS", "pod": "DoS",
    "smurf": "DoS", "teardrop": "DoS", "apache2": "DoS", "udpstorm": "DoS",
    "processtable": "DoS", "worm": "DoS",
    "ipsweep": "Probe", "nmap": "Probe", "portsweep": "Probe", "satan": "Probe",
    "mscan": "Probe", "saint": "Probe",
    "ftp_write": "R2L", "guess_passwd": "R2L", "imap": "R2L", "multihop": "R2L",
    "phf": "R2L", "spy": "R2L", "warezclient": "R2L", "warezmaster": "R2L",
    "sendmail": "R2L", "named": "R2L", "snmpgetattack": "R2L", "snmpguess": "R2L",
    "xlock": "R2L", "xsnoop": "R2L", "httptunnel": "R2L",
    "buffer_overflow": "U2R", "loadmodule": "U2R", "perl": "U2R", "rootkit": "U2R",
    "ps": "U2R", "sqlattack": "U2R", "xterm": "U2R",
}


# Lit le mode d'analyse et les chemins vers les resultats deja entraines.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyse le gain du contexte FlowTransformer par famille d'attaque."
    )
    parser.add_argument("--mode", choices=["nsl", "nf"], required=True)
    parser.add_argument("--results", required=True, help="Dossier contenant w1/w8/w8_shuffled.")
    parser.add_argument("--output", required=True)
    parser.add_argument("--train", help="NSL-KDD train avec en-tetes.")
    parser.add_argument("--test", help="NSL-KDD test avec en-tetes.")
    parser.add_argument("--data", help="CSV NF-CSE-CIC-IDS2018 prepare.")
    parser.add_argument("--max-rows", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


# Regroupe les labels NSL-KDD detailles dans les grandes familles d'attaque.
def nsl_family(label: str) -> str:
    clean = str(label).strip().rstrip(".")
    if clean == "normal":
        return "Benign"
    return NSL_ATTACK_FAMILY.get(clean, "Other")


# Regroupe les labels NF-CSE-CIC-IDS2018-v2 dans des familles lisibles.
def nf_family(label: str) -> str:
    clean = str(label).strip()
    low = clean.lower()
    if low == "benign":
        return "Benign"
    if "ddos" in low:
        return "DDoS"
    if low.startswith("dos "):
        return "DoS"
    if "bruteforce" in low or "brute force" in low:
        return "Brute Force"
    if "web" in low or "xss" in low or "sql injection" in low:
        return "Web attacks"
    if low == "bot":
        return "Bot"
    if "infilteration" in low or "infiltration" in low:
        return "Infiltration"
    return clean


# Recharge NSL-KDD avec son split officiel et la famille associee a chaque ligne.
def load_nsl(train_path: str, test_path: str) -> tuple[pd.DataFrame, pd.Series]:
    train = pd.read_csv(train_path).drop(columns=["class_binary"], errors="ignore")
    test = pd.read_csv(test_path).drop(columns=["class_binary"], errors="ignore")
    train["is_test"] = 1
    test["is_test"] = 0
    dataset = pd.concat([train, test], ignore_index=True)
    families = dataset["class"].map(nsl_family)
    return dataset, families


# Reutilise la specification Unified Flow Format adaptee au champ de split local.
def nf_specification() -> DatasetSpecification:
    base = NamedDatasetSpecifications.unified_flow_format
    return DatasetSpecification(
        include_fields=base.include_fields,
        categorical_fields=base.categorical_fields,
        class_column=base.class_column,
        benign_label=base.benign_label,
        test_column="is_test",
    )


# Charge le dataset NF prepare, nettoie les valeurs numeriques et extrait les familles.
def load_nf(path: str, max_rows: int | None) -> tuple[pd.DataFrame, pd.Series]:
    frame = pd.read_csv(path)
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

    spec = nf_specification()
    frame[spec.include_fields] = (
        frame[spec.include_fields]
        .replace([np.inf, -np.inf], 0)
        .fillna(0)
        .clip(lower=0)
    )
    columns = [column for column in frame.columns if column != "is_test"] + ["is_test"]
    frame = frame[columns]
    families = frame["Attack"].map(nf_family)
    return frame, families


# Reconstruit le meme FlowTransformer que pendant l'entrainement pour recharger ses poids.
def build_framework(seed: int, window_size: int, ordered: bool) -> FlowTransformer:
    random.seed(seed)
    np.random.seed(seed)
    tf.keras.utils.set_random_seed(seed)
    parameters = FlowTransformerParameters(
        window_size=window_size,
        mlp_layer_sizes=[128],
        mlp_dropout=0.1,
    )
    parameters._train_ensure_flows_are_ordered_within_windows = ordered
    parameters._train_draw_sequential_windows = False
    return FlowTransformer(
        pre_processing=StandardPreProcessing(n_categorical_levels=32),
        input_encoding=RecordLevelEmbed(64),
        sequential_model=BasicTransformer(2, 128, n_heads=2),
        classification_head=LastTokenClassificationHead(),
        params=parameters,
        rs=np.random.RandomState(seed),
    )


# Reconstruit les fenetres de test puis les convertit dans le format multi-entrees du modele.
def featurewise_eval_inputs(framework: FlowTransformer, indices: np.ndarray, ordered: bool) -> list[np.ndarray]:
    train_indices = np.argwhere(framework.training_mask).reshape(-1)
    windows = []
    for index in indices:
        if ordered:
            windows.append(framework.X.iloc[(index - framework.parameters.window_size) + 1:index + 1])
        else:
            context = framework.rs.choice(
                train_indices,
                size=framework.parameters.window_size,
                replace=True,
            )
            context[-1] = index
            windows.append(framework.X.iloc[context])

    sequence_length = len(windows[0])
    combined = pd.concat(windows)
    feature_columns_map = {}
    featurewise = []
    for feature in framework.model_input_spec.feature_names:
        if (
            feature in framework.model_input_spec.numeric_feature_names
            or framework.model_input_spec.categorical_format == CategoricalFormat.Integers
        ):
            feature_columns_map[feature] = feature
        else:
            feature_columns_map[feature] = [column for column in windows[0].columns if str(column).startswith(feature)]

    for feature in framework.model_input_spec.feature_names:
        values = combined[feature_columns_map[feature]].values
        values = np.array([values[i:i + sequence_length] for i in range(0, len(values), sequence_length)])
        featurewise.append(values)
    return featurewise


# Calcule rappel, precision et F1 pour chaque famille, variante et graine.
def compute_family_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, seed, family), group in frame.groupby(["variant", "seed", "family"]):
        if family == "Benign":
            continue
        tp = int(((group["y_true"] == 1) & (group["y_pred"] == 1)).sum())
        fn = int(((group["y_true"] == 1) & (group["y_pred"] == 0)).sum())
        fp = int(((group["y_true"] == 0) & (group["y_pred"] == 1)).sum())
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        rows.append({
            "variant": variant,
            "seed": seed,
            "family": family,
            "support": int(len(group)),
            "tp": tp,
            "fn": fn,
            "recall": recall,
            "precision_within_family": precision,
            "f1_within_family": f1,
        })
    return pd.DataFrame(rows)


# Trace le gain de rappel obtenu par le contexte ordonne W=8 face a W=1.
def save_gain_plot(summary: pd.DataFrame, output: Path, name: str, title: str) -> None:
    means = summary.pivot(index="family", columns="variant", values="recall_mean")
    if "w1" not in means.columns or "w8" not in means.columns:
        return
    gains = (means["w8"] - means["w1"]).sort_values()
    colors = ["#D9534F" if value < 0 else "#2878B5" for value in gains]
    fig, axis = plt.subplots(figsize=(8, 4.5))
    axis.barh(gains.index, gains.values, color=colors)
    axis.axvline(0, color="#333333", linewidth=1)
    axis.set_xlabel("Gain de rappel moyen (W=8 - W=1)")
    axis.set_title(title)
    axis.grid(axis="x", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / name, dpi=200)
    plt.close(fig)


# Compare les rappels moyens par famille pour les trois variantes de contexte.
def save_recall_plot(summary: pd.DataFrame, output: Path, name: str, title: str) -> None:
    families = list(summary["family"].drop_duplicates())
    x = np.arange(len(families))
    width = 0.25
    fig, axis = plt.subplots(figsize=(9, 4.8))
    for offset, variant in [(-width, "w1"), (0, "w8"), (width, "w8_shuffled")]:
        subset = summary[summary["variant"] == variant].set_index("family").reindex(families)
        axis.bar(
            x + offset,
            subset["recall_mean"],
            width=width,
            label=LABELS[variant],
        )
    axis.set_xticks(x, families, rotation=20, ha="right")
    axis.set_ylim(0, 1.05)
    axis.set_ylabel("Rappel moyen")
    axis.set_title(title)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / name, dpi=200)
    plt.close(fig)


# Pilote l'analyse famille par famille et exporte predictions, metriques et figures.
def main() -> None:
    args = parse_args()
    results_root = Path(args.results)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    if args.mode == "nsl":
        if not args.train or not args.test:
            raise SystemExit("--train et --test sont requis en mode nsl")
        dataset, families = load_nsl(args.train, args.test)
        specification = NamedDatasetSpecifications.nsl_kdd
        dataset_name = "NSL-KDD-family-context"
        cache_path = output / "cache_nsl"
    else:
        if not args.data:
            raise SystemExit("--data est requis en mode nf")
        dataset, families = load_nf(args.data, args.max_rows)
        specification = nf_specification()
        dataset_name = "NF-CSE-CIC-IDS2018-family-context"
        cache_path = output / "cache_nf"

    prediction_rows = []
    for variant in VARIANTS:
        for seed in SEEDS:
            run_dir = results_root / variant / f"seed_{seed}"
            weights = run_dir / "model.weights.h5"
            if not weights.exists():
                print(f"[SKIP] poids introuvables: {weights}", flush=True)
                continue
            window_size = 1 if variant == "w1" else 8
            ordered = variant != "w8_shuffled"
            print(f"[RUN] {args.mode} {variant} seed={seed}", flush=True)
            framework = build_framework(seed, window_size, ordered)
            (cache_path / variant).mkdir(parents=True, exist_ok=True)
            framework.load_dataset(
                dataset_name,
                dataset.copy(),
                specification,
                cache_path=str(cache_path / variant),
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
            model.load_weights(weights)
            eval_indices = np.argwhere(~framework.training_mask).reshape(-1)
            x_eval = featurewise_eval_inputs(framework, eval_indices, ordered)
            scores = model.predict(x_eval, batch_size=args.batch_size, verbose=False).reshape(-1)
            y_pred = (scores > 0.5).astype(int)
            y_true = (~(framework.y.astype(str) == str(specification.benign_label))).astype(int)[eval_indices]
            eval_families = families.iloc[eval_indices].reset_index(drop=True)
            run_predictions = pd.DataFrame({
                "variant": variant,
                "seed": seed,
                "row_index": eval_indices,
                "family": eval_families,
                "y_true": y_true.astype(int),
                "y_score": scores,
                "y_pred": y_pred,
            })
            run_predictions.to_csv(output / f"{args.mode}_{variant}_seed_{seed}_predictions.csv", index=False)
            prediction_rows.append(run_predictions)

    if not prediction_rows:
        raise SystemExit("Aucune prediction produite.")

    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.to_csv(output / f"{args.mode}_family_predictions.csv", index=False)
    metrics = compute_family_metrics(predictions)
    metrics.to_csv(output / f"{args.mode}_family_metrics_by_seed.csv", index=False)
    summary = (
        metrics.groupby(["variant", "family"])
        .agg(
            recall_mean=("recall", "mean"),
            recall_std=("recall", "std"),
            f1_mean=("f1_within_family", "mean"),
            f1_std=("f1_within_family", "std"),
            support_mean=("support", "mean"),
        )
        .reset_index()
    )
    summary.to_csv(output / f"{args.mode}_family_summary.csv", index=False)
    save_gain_plot(
        summary,
        output,
        f"{args.mode}_recall_gain_w8_vs_w1.png",
        "Gain de rappel par famille : W=8 ordonne vs W=1",
    )
    save_recall_plot(
        summary,
        output,
        f"{args.mode}_family_recall_by_context.png",
        "Rappel par famille et taille de contexte",
    )
    print(summary)
    print(f"Analyse enregistree dans: {output.resolve()}")


if __name__ == "__main__":
    main()
