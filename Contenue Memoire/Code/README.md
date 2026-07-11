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

## Extension deux etapes et ablations

Le script `train_nsl_kdd_two_stage.py` complete la reproduction avec une
strategie proche de Liu et Wu : une premiere classification binaire
`normal/attaque`, puis une classification des attaques en familles `DoS`,
`Probe`, `R2L` et `U2R`.

Test rapide :

```powershell
python train_nsl_kdd_two_stage.py `
  --train "..\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\smoke_two_stage `
  --variant transformer_only `
  --seed 42 --epochs-binary 1 --epochs-attack 1 --max-train 20000
```

Experience complete pour une variante :

```powershell
python train_nsl_kdd_two_stage.py `
  --train "..\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter2_two_stage `
  --variant full `
  --seed 42 --epochs-binary 20 --epochs-attack 20 --sae-epochs 10
```

Repeter avec les graines `43`, `44`, `45` et `46`, puis avec les variantes :

- `full` : SAE + reechantillonnage + Transformer ;
- `no_sae` : reechantillonnage + Transformer ;
- `no_sampling` : SAE + Transformer ;
- `transformer_only` : Transformer seul.

Agreger ensuite :

```powershell
python aggregate_two_stage.py --input results\chapter2_two_stage
```

Cette commande genere `summary_two_stage.csv`,
`two_stage_ablation_summary.png` et une matrice de confusion multiclasse
cumulee pour chaque variante.
