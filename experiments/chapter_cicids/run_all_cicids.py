"""Run all CICIDS-2017 temporal FlowTransformer variants and seeds."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


VARIANTS = ["w1", "w8_ordered", "w8_shuffled"]
SEEDS = [42, 43, 44, 45, 46]


# Lance toutes les combinaisons variante/graine du protocole CICIDS-2017.
def main() -> None:
    parser = argparse.ArgumentParser(description="Run all CICIDS-2017 temporal experiments.")
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="results/chapter_cicids")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--max-train", type=int, default=None)
    parser.add_argument("--max-test", type=int, default=None)
    args = parser.parse_args()

    root = Path(args.output)
    logs = root / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    runner = Path(__file__).with_name("run_cicids.py")
    total = len(VARIANTS) * len(SEEDS)
    index = 0

    for variant in VARIANTS:
        for seed in SEEDS:
            index += 1
            metrics = root / variant / f"seed_{seed}" / "metrics.json"
            if metrics.exists():
                print(f"[SKIP {index}/{total}] {variant} seed={seed}", flush=True)
                continue
            print(f"[RUN {index}/{total}] {variant} seed={seed}", flush=True)
            command = [
                sys.executable,
                str(runner),
                "--train",
                args.train,
                "--test",
                args.test,
                "--output",
                str(root),
                "--variant",
                variant,
                "--seed",
                str(seed),
                "--epochs",
                str(args.epochs),
                "--steps-per-epoch",
                str(args.steps_per_epoch),
                "--batch-size",
                str(args.batch_size),
                "--patience",
                str(args.patience),
            ]
            if args.max_train:
                command.extend(["--max-train", str(args.max_train)])
            if args.max_test:
                command.extend(["--max-test", str(args.max_test)])
            log_path = logs / f"{variant}_seed_{seed}.log"
            with log_path.open("w", encoding="utf-8") as log:
                process = subprocess.Popen(
                    command,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                return_code = process.wait()
            if return_code != 0:
                raise SystemExit(f"Echec de {variant} seed={seed}; voir {log_path}")
            result = json.loads(metrics.read_text(encoding="utf-8"))
            print(
                f"[DONE {index}/{total}] {variant} seed={seed} "
                f"F1={result['f1']:.4f} BA={result['accuracy_balanced']:.4f}",
                flush=True,
            )


if __name__ == "__main__":
    main()
