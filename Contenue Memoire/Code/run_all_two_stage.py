import argparse
import subprocess
import sys
from pathlib import Path


DEFAULT_VARIANTS = ["full", "no_sae", "no_sampling", "transformer_only"]
DEFAULT_SEEDS = [42, 43, 44, 45, 46]


# Lit les options communes pour lancer toutes les variantes deux etapes.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Lance toutes les experiences deux etapes Liu-Wu puis agrege les resultats."
    )
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="results/chapter2_two_stage")
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--epochs-binary", type=int, default=20)
    parser.add_argument("--epochs-attack", type=int, default=20)
    parser.add_argument("--sae-epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Relance meme si metrics.json existe deja.",
    )
    parser.add_argument(
        "--no-aggregate",
        action="store_true",
        help="Ne lance pas aggregate_two_stage.py a la fin.",
    )
    return parser.parse_args()


# Orchestre les runs variante/graine, journalise chaque execution puis lance l'agregation.
def main() -> None:
    args = parse_args()
    output = Path(args.output)
    logs = output / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    total = len(args.variants) * len(args.seeds)
    current = 0
    for variant in args.variants:
        for seed in args.seeds:
            current += 1
            metrics = output / variant / f"seed_{seed}" / "metrics.json"
            if metrics.exists() and not args.force:
                print(f"[SKIP {current}/{total}] {variant} seed={seed}", flush=True)
                continue

            command = [
                sys.executable,
                "train_nsl_kdd_two_stage.py",
                "--train",
                args.train,
                "--test",
                args.test,
                "--output",
                args.output,
                "--variant",
                variant,
                "--seed",
                str(seed),
                "--epochs-binary",
                str(args.epochs_binary),
                "--epochs-attack",
                str(args.epochs_attack),
                "--sae-epochs",
                str(args.sae_epochs),
                "--batch-size",
                str(args.batch_size),
            ]
            if args.max_train is not None:
                command.extend(["--max-train", str(args.max_train)])

            log_path = logs / f"{variant}_seed_{seed}.log"
            print(f"[RUN {current}/{total}] {variant} seed={seed}", flush=True)
            with log_path.open("w", encoding="utf-8") as log_file:
                process = subprocess.run(
                    command,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                )
            if process.returncode != 0:
                raise SystemExit(
                    f"Echec de {variant} seed={seed}; voir {log_path}"
                )
            print(f"[DONE {current}/{total}] {variant} seed={seed}", flush=True)

    if not args.no_aggregate:
        print("[AGGREGATE] aggregate_two_stage.py", flush=True)
        subprocess.run(
            [sys.executable, "aggregate_two_stage.py", "--input", args.output],
            check=True,
        )


if __name__ == "__main__":
    main()
