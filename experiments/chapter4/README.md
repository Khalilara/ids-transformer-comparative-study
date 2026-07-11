# Protocole du chapitre 4

Ce dossier prepare l'experience a venir sur `NF-CSE-CIC-IDS2018-v2`.
L'objectif est de passer d'un benchmark ancien, NSL-KDD, a un dataset NetFlow
plus recent et beaucoup plus volumineux.

## 1. Preparer un sous-ensemble reproductible

Le fichier original contient pres de 18,9 millions de flows. Pour les premiers
tests, on fabrique un sous-ensemble stratifie par type d'attaque.

```powershell
& "..\..\.venv311\Scripts\python.exe" prepare_nf_cse_cic_ids2018.py `
  --input "..\..\Contenue Memoire\Datasets\NF-CSE-CIC-IDS2018-v2\data\NF-CSE-CIC-IDS2018-v2.csv" `
  --output data\nf_cse_cic_ids2018_chapter4.csv `
  --stats-output data\nf_cse_cic_ids2018_chapter4_stats.json `
  --benign 200000 --attack-per-class 50000 --seed 42
```

Le CSV genere contient une colonne `is_test` en derniere position :

- `1` pour l'entrainement ;
- `0` pour le test.

## 2. Smoke test FlowTransformer

```powershell
& "..\..\.venv311\Scripts\python.exe" run_flowtransformer_nf.py `
  --data data\nf_cse_cic_ids2018_chapter4.csv `
  --output results\smoke_flowtransformer `
  --variant w8 --seed 42 --epochs 1 --steps-per-epoch 2 --max-rows 10000
```

## 3. Runs complets FlowTransformer

```powershell
& "..\..\.venv311\Scripts\python.exe" run_all_flowtransformer_nf.py `
  --data data\nf_cse_cic_ids2018_chapter4.csv `
  --output results\chapter4_flowtransformer `
  --epochs 20 --steps-per-epoch 128
```

Les variantes sont les memes que dans le chapitre 3 : `w1`, `w8`,
`w8_shuffled`. Cela permet de comparer l'effet du contexte inter-flows sur
NSL-KDD et sur un dataset NetFlow moderne.

## 4. Agreger les resultats

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_chapter4.py `
  --input results\chapter4_pilot
```

Cette commande produit `all_runs.csv`, `summary.csv` et les figures de
comparaison utilisees dans le manuscrit.

## 5. Analyse par famille d'attaque

Depuis la racine du depot, apres les runs FlowTransformer :

```powershell
& ".\.venv311\Scripts\python.exe" experiments\analyze_context_by_family.py `
  --mode nf `
  --results experiments\chapter4\results\chapter4_pilot `
  --output experiments\context_family_analysis `
  --data "experiments\chapter4\data\nf_cse_cic_ids2018_chapter4.csv" `
  --max-rows 100000
```

Cette analyse compare le rappel de `w1`, `w8` et `w8_shuffled` pour les familles
Bot, Brute Force, DDoS, DoS, Infiltration et Web attacks. Elle permet de verifier
si le contexte inter-flows aide vraiment les attaques qui devraient etre
multi-flows.
