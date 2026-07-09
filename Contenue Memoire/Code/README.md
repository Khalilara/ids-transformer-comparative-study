# Experience du chapitre 2

Ce dossier reproduit la classification binaire de Liu et Wu sur le split
officiel NSL-KDD. Le test officiel reste intact. Le split de validation,
l'auto-encodeur et le reechantillonnage utilisent uniquement les donnees
d'entrainement.

## Installation

Depuis le dossier `Contenue Memoire/Code` :

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Test rapide

```powershell
python train_nsl_kdd.py `
  --train "..\Datasets\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD_Test_with_headers.csv" `
  --output results\smoke `
  --epochs 1 --sae-epochs 1 --max-train 2000 --no-use-sampling
```

## Experience complete

```powershell
python train_nsl_kdd.py `
  --train "..\Datasets\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter2 `
  --seed 42 --epochs 20 --sae-epochs 10
```

Repeter la commande avec les graines `43`, `44`, `45` et `46`. Chaque
execution cree un sous-dossier contenant :

- `metrics.json` et `config.json` ;
- `history.csv`, `predictions.csv` et `confusion_matrix.csv` ;
- `learning_curves.png`, `confusion_matrix.png` et `test_metrics.png` ;
- les poids `model.pt` et `sae.pt`.

Agreger ensuite les cinq executions :

```powershell
python aggregate_results.py --input results\chapter2
```

Cette commande genere `summary.csv`, `all_seeds.csv` et
`summary_metrics.png`. Les PNG peuvent etre integres directement au manuscrit.
