# CICIDS-2017 temporal experiment

This experiment tests the central thesis question under a stricter temporal
protocol: does an inter-flow context window help when the dataset preserves an
actual chronology?

## Dataset

Use the official CICIDS-2017 `TrafficLabelling` CSV files, because they contain
`Timestamp` and `Label`. The `MachineLearningCVE` files are not enough for this
experiment because they do not contain timestamps.

Expected folder:

```powershell
Contenue Memoire\Datasets\CICIDS-2017\TrafficLabelling
```

## 1. Prepare the temporal split

From the repository root:

```powershell
cd "C:\Users\hp\Downloads\Memoire_ING3_Template\Memoire_ING3_Template\experiments\chapter_cicids"

& "..\..\.venv311\Scripts\python.exe" prepare_cicids2017.py `
  --input-dir "..\..\Contenue Memoire\Datasets\CICIDS-2017\TrafficLabelling" `
  --output-dir data\cicids2017_temporal
```

The script writes:

- `data\cicids2017_temporal\train.csv`
- `data\cicids2017_temporal\test.csv`
- `data\cicids2017_temporal\cicids2017_temporal.csv`
- `data\cicids2017_temporal\stats.json`

Split policy:

- Monday, Tuesday, Wednesday: train
- Thursday, Friday: test
- all rows sorted by `Timestamp`
- empty/unlabelled rows removed

## 2. Smoke test

Run one fast check before launching the full experiment:

```powershell
& "..\..\.venv311\Scripts\python.exe" run_cicids.py `
  --train data\cicids2017_temporal\train.csv `
  --test data\cicids2017_temporal\test.csv `
  --output results\smoke `
  --variant w1 `
  --seed 42 `
  --epochs 1 `
  --steps-per-epoch 2 `
  --max-train 20000 `
  --max-test 10000
```

## 3. Temporal block subset

For the main temporal-context experiment, prefer a subset made of continuous
blocks around attacks.  This preserves real neighbouring flows for `W=8`.

```powershell
& "..\..\.venv311\Scripts\python.exe" prepare_cicids2017_blocks.py `
  --train data\cicids2017_temporal\train.csv `
  --test data\cicids2017_temporal\test.csv `
  --output-dir data\cicids2017_temporal_blocks `
  --target-train-rows 300000 `
  --target-test-rows 100000 `
  --block-radius 4000
```

Then run FlowTransformer on the block dataset without `--max-train` or
`--max-test`:

```powershell
& "..\..\.venv311\Scripts\python.exe" run_all_cicids.py `
  --train data\cicids2017_temporal_blocks\train.csv `
  --test data\cicids2017_temporal_blocks\test.csv `
  --output results\chapter_cicids_blocks `
  --epochs 20 `
  --steps-per-epoch 128
```

## 4. Full runs

The full file can also be used, but it is memory-heavy because FlowTransformer
builds the complete evaluation set in memory.  Use the continuous block subset
above on ordinary workstations.

```powershell
& "..\..\.venv311\Scripts\python.exe" run_all_cicids.py `
  --train data\cicids2017_temporal\train.csv `
  --test data\cicids2017_temporal\test.csv `
  --output results\chapter_cicids `
  --epochs 20 `
  --steps-per-epoch 128
```

Variants:

- `w1`: isolated flow
- `w8_ordered`: eight consecutive flows in temporal order
- `w8_shuffled`: eight flows where the context is random and only the last flow
  is the evaluated flow

Seeds:

- `42`, `43`, `44`, `45`, `46`

## 5. Aggregate results

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_cicids.py `
  --input results\chapter_cicids_blocks
```

Outputs:

- `aggregated_results.csv`
- `summary.csv`
- `latex_table.tex`
- `family_results.csv`
- `figures\comparison_variants.png`
- `figures\recall_by_family.png`
- `figures\recall_gain.png`
- `figures\false_alarm_rate.png`
- `figures\confusion_w1.png`
- `figures\confusion_w8_ordered.png`
- `figures\confusion_w8_shuffled.png`

## Interpretation

If `w8_ordered` clearly outperforms both `w1` and `w8_shuffled`, the experiment
supports the hypothesis that temporal inter-flow context is useful.

If the three variants remain close, the conclusion is different but still
scientifically useful: adding a sequential Transformer is not enough; the
dataset and the operational signal must expose a temporal structure that the
model can exploit.
