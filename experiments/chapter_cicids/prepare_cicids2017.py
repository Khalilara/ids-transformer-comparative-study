"""Prepare CICIDS-2017 for a strict temporal FlowTransformer experiment.

The goal is not to make another random benchmark split.  CICIDS-2017 is useful
here because its CSV files correspond to working days.  We therefore keep the
chronology explicit: Monday to Wednesday are used for training, Thursday and
Friday for evaluation.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd


TRAIN_PREFIXES = ("Monday", "Tuesday", "Wednesday")
DROP_COLUMNS = {"Flow ID", "Source IP", "Destination IP"}


# Rend les noms de colonnes compatibles avec les entrées Keras.
def safe_column_name(column: str) -> str:
    """Return a stable column name accepted by Keras input layers."""

    column = str(column).strip()
    if column in {"Timestamp", "Label"}:
        return column
    column = column.replace("/", "_per_")
    column = re.sub(r"[^0-9A-Za-z_]+", "_", column)
    column = re.sub(r"_+", "_", column).strip("_")
    return column


# Lit les chemins et paramètres de préparation du split temporel CICIDS-2017.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare CICIDS-2017 temporal split.")
    parser.add_argument(
        "--input-dir",
        required=True,
        help="Folder containing the CICIDS-2017 TrafficLabelling CSV files.",
    )
    parser.add_argument("--output-dir", default="data/cicids2017_temporal")
    parser.add_argument("--chunksize", type=int, default=200_000)
    parser.add_argument(
        "--max-rows-per-file",
        type=int,
        default=None,
        help="Optional smoke-test cap applied after reading/cleaning each CSV.",
    )
    return parser.parse_args()


# Nettoie et déduplique les noms de colonnes des fichiers CICIDS.
def normalize_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Strip CICIDS column-name spaces and harmonize duplicate feature names."""

    frame = frame.copy()
    frame.columns = [safe_column_name(column) for column in frame.columns]
    seen: dict[str, int] = {}
    new_columns: list[str] = []
    for column in frame.columns:
        if column not in seen:
            seen[column] = 0
            new_columns.append(column)
        else:
            seen[column] += 1
            new_columns.append(f"{column}.{seen[column]}")
    frame.columns = new_columns
    return frame


# Lit un fichier CICIDS par chunks et conserve seulement les lignes exploitables.
def read_one_file(path: Path, chunksize: int, max_rows: int | None) -> pd.DataFrame:
    """Read one CICIDS CSV robustly.

    The official files include latin1 characters in WebAttack labels and one
    file contains fully empty rows.  They are removed here because they carry no
    flow, timestamp or label information.
    """

    chunks: list[pd.DataFrame] = []
    total = 0
    for chunk in pd.read_csv(
        path,
        chunksize=chunksize,
        encoding="latin1",
        skipinitialspace=True,
        low_memory=False,
    ):
        chunk = normalize_columns(chunk)
        if "Timestamp" not in chunk.columns or "Label" not in chunk.columns:
            raise ValueError(f"{path.name} must contain Timestamp and Label columns.")

        chunk = chunk.dropna(how="all")
        chunk = chunk.dropna(subset=["Timestamp", "Label"])
        chunk["Label"] = (
            chunk["Label"].astype(str).str.strip().str.replace("\x96", "-", regex=False)
        )
        chunk["Timestamp"] = pd.to_datetime(
            chunk["Timestamp"], errors="coerce", dayfirst=True
        )
        chunk = chunk.dropna(subset=["Timestamp"])
        chunks.append(chunk)
        total += len(chunk)
        if max_rows is not None and total >= max_rows:
            break

    if not chunks:
        raise ValueError(f"No usable rows found in {path}")

    frame = pd.concat(chunks, ignore_index=True)
    if max_rows is not None and len(frame) > max_rows:
        frame = frame.iloc[:max_rows].copy()
    frame["source_file"] = path.name
    return frame


# Convertit les features en valeurs numériques et remplace NaN/infini.
def clean_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep FlowTransformer-compatible fields and replace invalid numerics."""

    safe_drop_columns = {safe_column_name(column) for column in DROP_COLUMNS}
    frame = frame.drop(columns=[c for c in safe_drop_columns if c in frame.columns])
    for column in frame.columns:
        if column in {"Timestamp", "Label", "source_file"}:
            continue
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
        frame[column] = frame[column].replace([np.inf, -np.inf], np.nan).fillna(0)
    return frame


# Regroupe les labels détaillés CICIDS en grandes familles d'attaques.
def label_family(label: str) -> str:
    label = str(label)
    if label == "BENIGN":
        return "Benign"
    if label.startswith("DoS") or label == "Heartbleed":
        return "DoS"
    if label == "DDoS":
        return "DDoS"
    if "Patator" in label:
        return "Brute Force"
    if label.startswith("Web Attack"):
        return "Web"
    if label == "Infiltration":
        return "Infiltration"
    if label == "Bot":
        return "Bot"
    if label == "PortScan":
        return "PortScan"
    return "Other"


# Associe les fichiers lundi-mercredi au train et jeudi-vendredi au test.
def split_name(path: Path) -> str:
    return "train" if path.name.startswith(TRAIN_PREFIXES) else "test"


# Résume la distribution temporelle et les classes d'un split.
def distribution(frame: pd.DataFrame) -> dict[str, object]:
    labels = frame["Label"].value_counts().to_dict()
    families = frame["attack_family"].value_counts().to_dict()
    return {
        "rows": int(len(frame)),
        "time_min": str(frame["Timestamp"].min()),
        "time_max": str(frame["Timestamp"].max()),
        "labels": {str(k): int(v) for k, v in labels.items()},
        "families": {str(k): int(v) for k, v in families.items()},
    }


# Prépare le dataset temporel complet et vérifie que train précède test.
def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(input_dir.glob("*.csv"))
    if not files:
        raise SystemExit(f"No CSV file found in {input_dir}")

    train_parts: list[pd.DataFrame] = []
    test_parts: list[pd.DataFrame] = []
    file_stats: dict[str, object] = {}

    for file_path in files:
        print(f"[READ] {file_path.name}", flush=True)
        frame = read_one_file(file_path, args.chunksize, args.max_rows_per_file)
        frame = clean_features(frame)
        frame["attack_family"] = frame["Label"].map(label_family)
        frame = frame.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)
        file_stats[file_path.name] = distribution(frame)
        if split_name(file_path) == "train":
            train_parts.append(frame)
        else:
            test_parts.append(frame)

    train = pd.concat(train_parts, ignore_index=True).sort_values(
        "Timestamp", kind="mergesort"
    )
    test = pd.concat(test_parts, ignore_index=True).sort_values(
        "Timestamp", kind="mergesort"
    )

    train["is_test"] = 1
    test["is_test"] = 0
    train = train.reset_index(drop=True)
    test = test.reset_index(drop=True)

    if train["Timestamp"].max() >= test["Timestamp"].min():
        raise ValueError("Temporal split is invalid: train overlaps test.")

    # Keep the split flag as last column because FlowTransformer requires it.
    common_columns = [column for column in train.columns if column in test.columns]
    common_columns = [column for column in common_columns if column != "is_test"] + ["is_test"]
    train = train[common_columns]
    test = test[common_columns]

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    combined_path = output_dir / "cicids2017_temporal.csv"
    stats_path = output_dir / "stats.json"

    train.to_csv(train_path, index=False)
    test.to_csv(test_path, index=False)
    pd.concat([train, test], ignore_index=True).to_csv(combined_path, index=False)

    stats = {
        "source": str(input_dir),
        "train_file": str(train_path),
        "test_file": str(test_path),
        "combined_file": str(combined_path),
        "split_policy": "Monday-Wednesday train; Thursday-Friday test; sorted by Timestamp",
        "leakage_check": {
            "train_max_timestamp": str(train["Timestamp"].max()),
            "test_min_timestamp": str(test["Timestamp"].min()),
            "train_before_test": bool(train["Timestamp"].max() < test["Timestamp"].min()),
        },
        "train": distribution(train),
        "test": distribution(test),
        "files": file_stats,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats["leakage_check"], indent=2))
    print(f"Prepared dataset written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
