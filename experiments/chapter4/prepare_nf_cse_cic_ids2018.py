import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split


FEATURE_COLUMNS = [
    "NUM_PKTS_UP_TO_128_BYTES", "SRC_TO_DST_SECOND_BYTES", "OUT_PKTS",
    "OUT_BYTES", "NUM_PKTS_128_TO_256_BYTES", "DST_TO_SRC_AVG_THROUGHPUT",
    "DURATION_IN", "L4_SRC_PORT", "ICMP_TYPE", "PROTOCOL",
    "SERVER_TCP_FLAGS", "IN_PKTS", "NUM_PKTS_512_TO_1024_BYTES",
    "CLIENT_TCP_FLAGS", "TCP_WIN_MAX_IN", "NUM_PKTS_256_TO_512_BYTES",
    "SHORTEST_FLOW_PKT", "MIN_IP_PKT_LEN", "LONGEST_FLOW_PKT",
    "L4_DST_PORT", "MIN_TTL", "DST_TO_SRC_SECOND_BYTES",
    "NUM_PKTS_1024_TO_1514_BYTES", "DURATION_OUT",
    "FLOW_DURATION_MILLISECONDS", "TCP_FLAGS", "MAX_TTL",
    "SRC_TO_DST_AVG_THROUGHPUT", "ICMP_IPV4_TYPE", "MAX_IP_PKT_LEN",
    "RETRANSMITTED_OUT_BYTES", "IN_BYTES", "RETRANSMITTED_IN_BYTES",
    "TCP_WIN_MAX_OUT", "L7_PROTO", "RETRANSMITTED_OUT_PKTS",
    "RETRANSMITTED_IN_PKTS",
]
LABEL_COLUMNS = ["Label", "Attack"]
USE_COLUMNS = FEATURE_COLUMNS + LABEL_COLUMNS


# Lit les chemins et quotas pour créer un sous-ensemble NF reproductible.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Prepare un sous-ensemble reproductible de NF-CSE-CIC-IDS2018-v2."
    )
    parser.add_argument("--input", required=True, help="CSV original NF-CSE-CIC-IDS2018-v2.")
    parser.add_argument("--output", default="data/nf_cse_cic_ids2018_chapter4.csv")
    parser.add_argument("--stats-output", default="data/nf_cse_cic_ids2018_chapter4_stats.json")
    parser.add_argument("--benign", type=int, default=200000)
    parser.add_argument("--attack-per-class", type=int, default=50000)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--chunksize", type=int, default=250000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


# Donne le quota de lignes à conserver selon que la classe est bénigne ou attaque.
def cap_for_attack(attack: str, benign_cap: int, attack_cap: int) -> int:
    return benign_cap if attack == "Benign" else attack_cap


# Ajoute un nouveau chunk au réservoir d'une classe sans dépasser le quota fixé.
def bounded_concat(
    current: pd.DataFrame | None,
    incoming: pd.DataFrame,
    cap: int,
    seed: int,
) -> pd.DataFrame:
    if current is None:
        merged = incoming
    else:
        merged = pd.concat([current, incoming], ignore_index=True)
    if len(merged) > cap:
        merged = merged.sample(n=cap, random_state=seed)
    return merged.reset_index(drop=True)


# Parcourt le gros CSV par chunks, échantillonne par classe, crée train/test et stats.
def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_path = Path(args.output)
    stats_path = Path(args.stats_output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats_path.parent.mkdir(parents=True, exist_ok=True)

    reservoirs: dict[str, pd.DataFrame] = {}
    full_counts: dict[str, int] = {}
    sampled_counts: dict[str, int] = {}
    total_rows = 0

    reader = pd.read_csv(input_path, usecols=USE_COLUMNS, chunksize=args.chunksize)
    for chunk_index, chunk in enumerate(reader, start=1):
        total_rows += len(chunk)
        chunk = chunk.replace([float("inf"), float("-inf")], 0).fillna(0)
        for attack, group in chunk.groupby("Attack", sort=False):
            attack = str(attack)
            full_counts[attack] = full_counts.get(attack, 0) + len(group)
            cap = cap_for_attack(attack, args.benign, args.attack_per_class)
            reservoirs[attack] = bounded_concat(
                reservoirs.get(attack),
                group,
                cap,
                args.seed + chunk_index,
            )
            sampled_counts[attack] = len(reservoirs[attack])
        if chunk_index % 10 == 0:
            print(
                f"[Lecture] chunks={chunk_index} lignes={total_rows:,} "
                f"classes={len(reservoirs)}",
                flush=True,
            )

    sample = pd.concat(reservoirs.values(), ignore_index=True)
    sample = sample.sample(frac=1.0, random_state=args.seed).reset_index(drop=True)
    stratify = sample["Attack"] if sample["Attack"].value_counts().min() >= 2 else sample["Label"]
    train, test = train_test_split(
        sample,
        test_size=args.test_size,
        random_state=args.seed,
        stratify=stratify,
    )
    train = train.copy()
    test = test.copy()
    train["is_test"] = 1
    test["is_test"] = 0
    prepared = pd.concat([train, test], ignore_index=True)
    prepared.to_csv(output_path, index=False)

    stats = {
        "source": str(input_path),
        "output": str(output_path),
        "seed": args.seed,
        "source_rows_seen": total_rows,
        "prepared_rows": len(prepared),
        "train_rows": len(train),
        "test_rows": len(test),
        "full_attack_counts": full_counts,
        "sampled_attack_counts": {
            attack: int(len(frame)) for attack, frame in reservoirs.items()
        },
        "prepared_label_counts": prepared["Label"].value_counts().to_dict(),
        "prepared_attack_counts": prepared["Attack"].value_counts().to_dict(),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))
    print(f"Dataset prepare: {output_path.resolve()}")


if __name__ == "__main__":
    main()
