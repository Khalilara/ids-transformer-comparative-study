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
  --train "..\..\Contenue Memoire\Datasets\NSL_KDD_Train_with_headers.csv" `
  --test "..\..\Contenue Memoire\Datasets\NSL_KDD_Test_with_headers.csv" `
  --output results\smoke --variant w8 --seed 42 `
  --epochs 1 --steps-per-epoch 2 --max-train 3000 --max-test 1000
```

## Experiences completes

```powershell
$variants = "w1", "w8", "w8_shuffled"
$seeds = 42, 43, 44, 45, 46
foreach ($variant in $variants) {
  foreach ($seed in $seeds) {
    & "..\..\.venv311\Scripts\python.exe" run_chapter3.py `
      --train "..\..\Contenue Memoire\Datasets\NSL_KDD_Train_with_headers.csv" `
      --test "..\..\Contenue Memoire\Datasets\NSL_KDD_Test_with_headers.csv" `
      --output results\chapter3 --variant $variant --seed $seed `
      --epochs 20 --steps-per-epoch 128 --patience 5
  }
}
```

Puis :

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_chapter3.py `
  --input results\chapter3
```

Chaque execution conserve sa configuration, ses poids, ses historiques et ses
figures. Les poids, caches et resultats bruts restent exclus de Git.
