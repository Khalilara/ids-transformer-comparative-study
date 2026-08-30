import argparse
import json
import subprocess
import sys
from pathlib import Path


VARIANTS = ["w1", "w8", "w8_shuffled"]
SEEDS = [42, 43, 44, 45, 46]


# Lance toutes les variantes FlowTransformer NSL-KDD sur les graines definies.
def main() -> None:
    parser = argparse.ArgumentParser(description="Lance les 15 runs du chapitre 3.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="results/chapter3")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    args = parser.parse_args()
    root = Path(args.output)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("run_chapter3.py")

    for variant in VARIANTS:
        for seed in SEEDS:
            metrics = root / variant / f"seed_{seed}" / "metrics.json"
            if metrics.exists():
                print(f"[SKIP] {variant} seed={seed}", flush=True)
                continue
            print(f"[RUN] {variant} seed={seed}", flush=True)
            command = [
                sys.executable,
                str(runner),
                "--train", args.train,
                "--test", args.test,
                "--output", str(root),
                "--variant", variant,
                "--seed", str(seed),
                "--epochs", str(args.epochs),
                "--steps-per-epoch", str(args.steps_per_epoch),
                "--patience", str(args.patience),
            ]
            log_path = logs / f"{variant}_seed_{seed}.log"
            with log_path.open("w", encoding="utf-8") as log:
                completed = subprocess.run(
                    command, stdout=log, stderr=subprocess.STDOUT, text=True
                )
            if completed.returncode != 0:
                raise SystemExit(f"Echec de {variant} seed={seed}; voir {log_path}")
            result = json.loads(metrics.read_text(encoding="utf-8"))
            print(
                f"[DONE] {variant} seed={seed} "
                f"F1={result['f1']:.4f} BA={result['accuracy_balanced']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
