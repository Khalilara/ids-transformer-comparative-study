# Protocole du chapitre 3

Le coeur de l'experience est le clone officiel de
[`liamdm/FlowTransformer`](https://github.com/liamdm/FlowTransformer).
Les changements locaux sont limites a la compatibilite Keras et a un parametre
permettant d'evaluer des fenetres ordonnees ou melangees.

Apres le clonage du depot principal :

```powershell
git submodule update --init --recursive
git -C "..\..\Contenue Memoire\ch3_flowtransformer" apply `
  "..\..\experiments\chapter3\flowtransformer-local.patch"
```

Trois variantes sont comparees sur le split officiel NSL-KDD :

- `w1` : un flow isole ;
- `w8` : huit lignes consecutives ;
- `w8_shuffled` : le flow courant avec sept contextes tires dans le train.

NSL-KDD n'est pas une capture temporelle fiable. Cette ablation mesure donc
l'effet de l'ordre des lignes du benchmark, pas une causalite reseau reelle.

## Test rapide

Depuis ce dossier :

```powershell
& "..\..\.venv311\Scripts\python.exe" run_chapter3.py `
  --train "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\smoke --variant w8 --seed 42 `
  --epochs 1 --steps-per-epoch 2 --max-train 3000 --max-test 1000
```

## Experiences completes

```powershell
& "..\..\.venv311\Scripts\python.exe" run_all.py `
  --train "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter3 --epochs 20 --steps-per-epoch 128
```

Puis :

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_chapter3.py `
  --input results\chapter3
```

Chaque execution conserve sa configuration, ses poids, ses historiques et ses
figures. Les poids, caches et resultats bruts restent exclus de Git.

## Analyse par famille d'attaque

Depuis la racine du depot, apres les runs complets :

```powershell
& ".\.venv311\Scripts\python.exe" experiments\analyze_context_by_family.py `
  --mode nsl `
  --results experiments\chapter3\results\chapter3 `
  --output experiments\context_family_analysis `
  --train "Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv"
```

La commande produit un resume par famille, les predictions exportees et deux
figures : rappel par famille et gain `W=8 - W=1`.
