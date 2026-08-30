"""Build a CICIDS-2017 subset made of continuous temporal attack blocks.

The previous `--max-train/--max-test` option is useful to avoid memory errors,
but it samples rows and then sorts them again.  That keeps the global chronology
but creates holes between neighbouring flows.  This script instead extracts
contiguous row intervals around attack periods, so a FlowTransformer with W=8
sees actual neighbours from the original trace.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


META_COLUMNS = {"Timestamp", "Label", "attack_family", "source_file", "is_test"}


# Lit les paramètres de création des blocs temporels continus.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Create continuous CICIDS-2017 temporal blocks.")
    parser.add_argument("--train", required=True, help="Prepared full train.csv.")
    parser.add_argument("--test", required=True, help="Prepared full test.csv.")
    parser.add_argument("--output-dir", default="data/cicids2017_temporal_blocks")
    parser.add_argument("--target-train-rows", type=int, default=300_000)
    parser.add_argument("--target-test-rows", type=int, default=100_000)
    parser.add_argument(
        "--block-radius",
        type=int,
        default=4_000,
        help="Rows kept before and after each selected attack centre.",
    )
    parser.add_argument(
        "--centres-per-family",
        type=int,
        default=3,
        help="Temporal centres selected per attack family: first, middle, last by default.",
    )
    return parser.parse_args()


# Charge un split CICIDS préparé et le retrie par timestamp.
def load_frame(path: str) -> pd.DataFrame:
    frame = pd.read_csv(path, low_memory=False)
    if not {"Timestamp", "Label", "attack_family", "is_test"}.issubset(frame.columns):
        raise ValueError(f"{path} is not a prepared CICIDS-2017 split.")
    frame["Timestamp"] = pd.to_datetime(frame["Timestamp"], errors="coerce")
    frame = frame.dropna(subset=["Timestamp", "Label", "attack_family"])
    return frame.sort_values("Timestamp", kind="mergesort").reset_index(drop=True)


# Sélectionne des centres déterministes dans les périodes d'une famille d'attaque.
def pick_family_centres(indices: list[int], n_centres: int) -> list[int]:
    """Pick deterministic positions inside one attack family."""

    if not indices:
        return []
    if len(indices) <= n_centres:
        return indices
    if n_centres == 1:
        return [indices[len(indices) // 2]]
    positions = [round(i * (len(indices) - 1) / (n_centres - 1)) for i in range(n_centres)]
    return [indices[position] for position in positions]


# Fusionne les intervalles qui se chevauchent pour éviter les doublons.
def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    if not intervals:
        return []
    intervals = sorted(intervals)
    merged = [intervals[0]]
    for start, end in intervals[1:]:
        last_start, last_end = merged[-1]
        if start <= last_end + 1:
            merged[-1] = (last_start, max(last_end, end))
        else:
            merged.append((start, end))
    return merged


# Calcule le nombre de lignes couvertes par un intervalle.
def interval_size(interval: tuple[int, int]) -> int:
    return interval[1] - interval[0] + 1


# Réduit les intervalles si le nombre de lignes dépasse la cible.
def trim_intervals(
    intervals: list[tuple[int, int]],
    centres: list[int],
    target_rows: int,
) -> list[tuple[int, int]]:
    """Shrink selected intervals while preserving temporal continuity."""

    if sum(interval_size(interval) for interval in intervals) <= target_rows:
        return intervals

    # Rebuild smaller windows around all centres.  The radius is reduced until
    # the target size is reached.  This keeps the same temporal episodes but
    # removes less relevant context far away from attacks.
    low, high = 16, max(16, max(interval_size(i) for i in intervals) // 2)
    best = intervals
    while low <= high:
        radius = (low + high) // 2
        candidate = merge_intervals([(max(0, c - radius), c + radius) for c in centres])
        size = sum(interval_size(interval) for interval in candidate)
        if size <= target_rows:
            best = candidate
            low = radius + 1
        else:
            high = radius - 1
    return best


# Extrait des blocs continus autour des attaques pour préserver le voisinage temporel.
def select_blocks(
    frame: pd.DataFrame,
    target_rows: int,
    block_radius: int,
    centres_per_family: int,
) -> tuple[pd.DataFrame, dict[str, object]]:
    attack_frame = frame[frame["attack_family"] != "Benign"]
    if attack_frame.empty:
        raise ValueError("No attack rows found; cannot build temporal blocks.")

    intervals: list[tuple[int, int]] = []
    centres: list[int] = []
    selected_centres: dict[str, list[int]] = {}

    for family, group in attack_frame.groupby("attack_family", sort=True):
        family_indices = group.index.to_list()
        family_centres = pick_family_centres(family_indices, centres_per_family)
        selected_centres[str(family)] = family_centres
        centres.extend(family_centres)
        for centre in family_centres:
            start = max(0, centre - block_radius)
            end = min(len(frame) - 1, centre + block_radius)
            intervals.append((start, end))

    intervals = merge_intervals(intervals)
    intervals = trim_intervals(intervals, centres, target_rows)

    parts = [frame.iloc[start : end + 1] for start, end in intervals]
    subset = pd.concat(parts, ignore_index=True).sort_values("Timestamp", kind="mergesort")
    subset = subset.drop_duplicates().reset_index(drop=True)

    stats = {
        "target_rows": int(target_rows),
        "actual_rows": int(len(subset)),
        "block_radius_requested": int(block_radius),
        "centres_per_family": int(centres_per_family),
        "intervals": [{"start": int(s), "end": int(e), "rows": int(e - s + 1)} for s, e in intervals],
        "selected_centres": selected_centres,
        "labels": {str(k): int(v) for k, v in subset["Label"].value_counts().to_dict().items()},
        "families": {str(k): int(v) for k, v in subset["attack_family"].value_counts().to_dict().items()},
        "time_min": str(subset["Timestamp"].min()),
        "time_max": str(subset["Timestamp"].max()),
    }
    return subset, stats


# Résume les lignes, dates et familles présentes dans un dataframe.
def distribution(frame: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(len(frame)),
        "time_min": str(frame["Timestamp"].min()),
        "time_max": str(frame["Timestamp"].max()),
        "labels": {str(k): int(v) for k, v in frame["Label"].value_counts().to_dict().items()},
        "families": {str(k): int(v) for k, v in frame["attack_family"].value_counts().to_dict().items()},
    }


# Écrit un split en gardant la colonne is_test en dernière position.
def write_split(frame: pd.DataFrame, path: Path) -> None:
    columns = [column for column in frame.columns if column != "is_test"] + ["is_test"]
    frame[columns].to_csv(path, index=False)


# Construit les blocs train/test, vérifie l'absence de chevauchement et exporte.
def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train = load_frame(args.train)
    test = load_frame(args.test)

    train_blocks, train_stats = select_blocks(
        train, args.target_train_rows, args.block_radius, args.centres_per_family
    )
    test_blocks, test_stats = select_blocks(
        test, args.target_test_rows, args.block_radius, args.centres_per_family
    )

    if train_blocks["Timestamp"].max() >= test_blocks["Timestamp"].min():
        raise ValueError("Temporal leakage: train blocks overlap test blocks.")

    train_path = output_dir / "train.csv"
    test_path = output_dir / "test.csv"
    combined_path = output_dir / "cicids2017_temporal_blocks.csv"
    write_split(train_blocks, train_path)
    write_split(test_blocks, test_path)
    pd.concat([train_blocks, test_blocks], ignore_index=True).to_csv(combined_path, index=False)

    stats = {
        "source_train": str(args.train),
        "source_test": str(args.test),
        "split_policy": "continuous temporal blocks around attack periods; train remains before test",
        "leakage_check": {
            "train_max_timestamp": str(train_blocks["Timestamp"].max()),
            "test_min_timestamp": str(test_blocks["Timestamp"].min()),
            "train_before_test": bool(train_blocks["Timestamp"].max() < test_blocks["Timestamp"].min()),
        },
        "full_train": distribution(train),
        "full_test": distribution(test),
        "block_train": train_stats,
        "block_test": test_stats,
        "train_file": str(train_path),
        "test_file": str(test_path),
        "combined_file": str(combined_path),
    }
    (output_dir / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats["leakage_check"], indent=2))
    print("Train block families:", train_stats["families"])
    print("Test block families:", test_stats["families"])
    print(f"Temporal block dataset written to: {output_dir.resolve()}")


if __name__ == "__main__":
    main()
