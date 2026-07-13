# IDS Transformer Comparative Study

Ce dépôt accompagne un mémoire d'ingénieur sur la détection d'intrusions réseau
par architectures Transformer. L'objectif est de comprendre, reproduire et
comparer deux façons d'utiliser l'attention dans un système de détection
d'intrusion, ou IDS.

En langage simple : un IDS observe le trafic réseau et essaie de décider si une
communication est normale ou malveillante. Ce projet étudie si les Transformers,
connus pour leur capacité à relier des informations entre elles, peuvent aider à
mieux détecter ces attaques.

## Question étudiée

Le projet compare deux hypothèses :

1. **Regarder un flow isolé.**  
   Le modèle analyse une seule ligne de trafic réseau à la fois. Il cherche des
   relations entre les caractéristiques de ce flow : durée, protocole, nombre de
   paquets, volume d'octets, etc.

2. **Regarder une fenêtre de flows.**  
   Le modèle reçoit plusieurs flows voisins et tente d'utiliser leur contexte.
   L'idée est qu'une attaque peut parfois apparaître comme une succession
   d'événements plutôt que comme un signal isolé.

La question centrale est donc :

> Le contexte entre flows améliore-t-il réellement la détection d'intrusions, ou
> les signaux utiles sont-ils déjà contenus dans le flow courant ?

## Ce que contient le dépôt

Le dépôt ne contient pas seulement du code d'entraînement. Il documente une
démarche expérimentale complète :

- reproduction d'une approche inspirée de Liu et Wu (2023) sur NSL-KDD ;
- reproduction locale de FlowTransformer, à partir du code officiel de
  Manocchio et al. (2024) ;
- comparaison entre flow isolé, fenêtre ordonnée et fenêtre mélangée ;
- ablations pour isoler le rôle du SAE, du rééquilibrage et du Transformer ;
- validation pilote sur `NF-CSE-CIC-IDS2018-v2`, un dataset NetFlow plus récent ;
- analyse par familles d'attaques pour vérifier si le contexte aide certains
  types d'attaques plus que d'autres.

## Lecture rapide des résultats

Les résultats vont dans une direction nuancée :

- sur NSL-KDD, le modèle binaire détecte correctement une partie importante des
  attaques, mais le rappel reste incomplet ;
- la classification en familles d'attaques montre que les classes rares restent
  difficiles, notamment `R2L` et `U2R` ;
- FlowTransformer avec une fenêtre de huit flows apporte un gain global limité ;
- l'analyse par familles ne montre pas de bénéfice uniforme du contexte ;
- sur `NF-CSE-CIC-IDS2018-v2`, les scores globaux sont élevés, mais le contexte
  inter-flows ne domine pas clairement le flow isolé ;
- opérationnellement, le taux de fausses alertes reste une métrique importante,
  car il influence directement la charge de triage d'un analyste SOC.

La conclusion technique est donc prudente : les Transformers sont pertinents
pour modéliser des interactions entre caractéristiques, mais l'intérêt du
contexte inter-flows dépend fortement de la qualité temporelle du dataset et du
protocole d'évaluation.

## Structure du dépôt

```text
.
+-- Contenue Memoire/
|   +-- Code/                         # Expériences Liu-Wu / NSL-KDD
|   +-- Datasets/                     # Datasets locaux ou préparés
|   +-- ch3_flowtransformer/          # Code officiel FlowTransformer
+-- experiments/
|   +-- chapter3/                     # Reproduction FlowTransformer sur NSL-KDD
|   +-- chapter4/                     # Validation pilote sur NF-CSE-CIC-IDS2018-v2
|   +-- context_family_analysis/      # Analyse du rappel par famille d'attaque
+-- images/                          # Figures générées pour le mémoire
+-- biblio/                          # Articles et références de travail
+-- Manuscrit/                       # Sources LaTeX locales du mémoire
```

Les fichiers lourds générés automatiquement, les caches, les poids de modèles et
les prédictions détaillées ne sont pas destinés à être versionnés sans revue.

## Installation

Cloner le dépôt avec le sous-module FlowTransformer :

```powershell
git clone --recurse-submodules https://github.com/Khalilara/ids-transformer-comparative-study.git
cd ids-transformer-comparative-study
```

Créer ou activer un environnement Python, puis installer les dépendances du
chapitre 2 :

```powershell
python -m pip install -r "Contenue Memoire\Code\requirements.txt"
```

Préparer les fichiers NSL-KDD avec en-têtes :

```powershell
python experiments\prepare_nsl_kdd.py
```

Appliquer le patch local permettant d'exécuter FlowTransformer dans le protocole
du mémoire :

```powershell
git -C "Contenue Memoire\ch3_flowtransformer" apply `
  "experiments\chapter3\flowtransformer-local.patch"
```

## Reproduire les expériences principales

### 1. Baseline Liu-Wu sur NSL-KDD

```powershell
cd "Contenue Memoire\Code"

& "..\..\.venv311\Scripts\python.exe" train_nsl_kdd.py `
  --train "..\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter2 `
  --seed 42 --epochs 20 --sae-epochs 10
```

Agrégation des résultats :

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_results.py --input results\chapter2
```

### 2. Classification en deux étapes et ablations

```powershell
& "..\..\.venv311\Scripts\python.exe" train_nsl_kdd_two_stage.py `
  --train "..\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter2_two_stage `
  --variant full `
  --seed 42 --epochs-binary 20 --epochs-attack 20 --sae-epochs 10
```

Variantes disponibles :

- `full` : SAE + rééquilibrage + Transformer ;
- `no_sae` : sans réduction de dimension ;
- `no_sampling` : sans rééquilibrage ;
- `transformer_only` : Transformer seul, sans SAE ni sampling.

### 3. FlowTransformer sur NSL-KDD

```powershell
cd ..\..\experiments\chapter3

& "..\..\.venv311\Scripts\python.exe" run_all.py `
  --train "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Train_with_headers.csv" `
  --test "..\..\Contenue Memoire\Datasets\NSL_KDD\NSL_KDD_Test_with_headers.csv" `
  --output results\chapter3 `
  --epochs 20 --steps-per-epoch 128
```

Agrégation :

```powershell
& "..\..\.venv311\Scripts\python.exe" aggregate_chapter3.py --input results\chapter3
```

### 4. Validation pilote sur NF-CSE-CIC-IDS2018-v2

Préparation d'un sous-ensemble stratifié :

```powershell
cd ..\chapter4

& "..\..\.venv311\Scripts\python.exe" prepare_nf_cse_cic_ids2018.py `
  --input "..\..\Contenue Memoire\Datasets\NF-CSE-CIC-IDS2018-v2\data\NF-CSE-CIC-IDS2018-v2.csv" `
  --output data\nf_cse_cic_ids2018_chapter4.csv `
  --stats-output data\nf_cse_cic_ids2018_chapter4_stats.json `
  --benign 200000 --attack-per-class 50000 --seed 42
```

Exécution du pilote FlowTransformer :

```powershell
& "..\..\.venv311\Scripts\python.exe" run_all_flowtransformer_nf.py `
  --data data\nf_cse_cic_ids2018_chapter4.csv `
  --output results\chapter4_pilot `
  --epochs 5 --steps-per-epoch 64 --max-rows 100000
```

## Lire les résultats

Chaque expérience écrit ses sorties dans un dossier `results/` :

- métriques par graine ;
- fichiers de configuration ;
- historiques d'entraînement ;
- matrices de confusion ;
- agrégations en moyenne et écart-type.

Les scripts d'agrégation produisent les tableaux utilisés dans le mémoire. Les
figures finales sont placées dans `images/results/`.

## Points d'attention scientifique

Ce projet ne prétend pas démontrer que les Transformers résolvent à eux seuls la
détection d'intrusions. Il insiste au contraire sur plusieurs limites :

- NSL-KDD est ancien et ne représente pas une chronologie réseau fiable ;
- une fenêtre de flows consécutifs n'est pas forcément une vraie séquence
  causale ;
- les classes rares peuvent dominer l'interprétation scientifique ;
- un bon F1 global peut masquer des faiblesses par famille d'attaque ;
- le FAR doit être interprété comme un coût humain potentiel pour les équipes
  SOC.

Cette prudence fait partie du résultat : la reproductibilité ne consiste pas
seulement à relancer un modèle, mais aussi à borner ce que les scores permettent
réellement de conclure.

## Licence

Le code original de ce dépôt est publié sous licence MIT, voir
[`LICENSE`](LICENSE).

Les composants tiers conservent leurs propres conditions de réutilisation :

- le sous-module `Contenue Memoire/ch3_flowtransformer` dépend de la licence du
  projet FlowTransformer original ;
- les datasets doivent être utilisés selon les conditions de leurs auteurs ou
  plateformes de diffusion ;
- les articles scientifiques, PDF et documents bibliographiques ne sont pas
  couverts par la licence MIT du code.

## Références principales

- Y. Liu and L. Wu, "Intrusion Detection Model Based on Improved Transformer,"
  *Applied Sciences*, 13(10), 6251, 2023.
- L. D. Manocchio et al., "FlowTransformer: A Transformer Framework for
  Flow-based Network Intrusion Detection Systems," *Expert Systems with
  Applications*, 241, 122564, 2024.
- B. A. Alahmadi, L. Axon and I. Martinovic, "99% False Positives: A
  Qualitative Study of SOC Analysts' Perspectives on Security Alarms,"
  *USENIX Security*, 2022.
