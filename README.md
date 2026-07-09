# IDS Transformer Comparative Study

Reproducible comparison of two Transformer formulations for network intrusion
detection:

1. Liu and Wu (2023): classification of isolated NSL-KDD records with PyTorch;
2. Manocchio et al. (2024): windows of flows with the official FlowTransformer
   framework.

The experiments distinguish attention between features of one flow from
attention across a window of flows. NSL-KDD is not a reliable chronological
capture, so sequential results are interpreted as benchmark ablations rather
than proof of real temporal causality.

## Repository layout

- `Contenue Memoire/Code`: chapter 2 implementation and result aggregation;
- `experiments/chapter3`: chapter 3 driver, aggregation and local framework patch;
- `Contenue Memoire/ch3_flowtransformer`: official FlowTransformer Git submodule;
- `Contenue Memoire/Datasets`: official NSL-KDD train/test files;
- `experiments/prepare_nsl_kdd.py`: generation of header-based CSV files.

## Setup

```powershell
git clone --recurse-submodules https://github.com/Khalilara/ids-transformer-comparative-study.git
cd ids-transformer-comparative-study
python experiments\prepare_nsl_kdd.py
python -m pip install -r "Contenue Memoire\Code\requirements.txt"
```

Apply the documented compatibility and ablation patch to the official
FlowTransformer checkout:

```powershell
git -C "Contenue Memoire\ch3_flowtransformer" apply `
  "experiments\chapter3\flowtransformer-local.patch"
```

Detailed commands are available in:

- [`Contenue Memoire/Code/README.md`](Contenue%20Memoire/Code/README.md);
- [`experiments/chapter3/README.md`](experiments/chapter3/README.md).

Generated weights, caches, predictions and figures are intentionally ignored.
Summary CSV files and selected manuscript figures may be committed after review.

## Core references

- Y. Liu and L. Wu, "Intrusion Detection Model Based on Improved Transformer,"
  *Applied Sciences*, 13(10), 6251, 2023.
- L. D. Manocchio et al., "FlowTransformer: A Transformer Framework for
  Flow-based Network Intrusion Detection Systems," *Expert Systems with
  Applications*, 241, 122564, 2024.
