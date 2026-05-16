# IDS Transformer Comparative Study

This repository contains a reproduction of the improved Transformer model for
network intrusion detection (record-based) from Liu and Wu (Applied Sciences,
2023). It includes the model implementation, training script, and datasets used
for experiments on NSL-KDD.

## Contents

- `Contenue Memoire/liu_wu_transformer.py`
  - PyTorch implementation of the improved Transformer encoder for tabular IDS.
- `Contenue Memoire/train_nsl_kdd.py`
  - End-to-end training script with preprocessing, SAE, sampling, and metrics.
- `Contenue Memoire/Datasets/NSL_KDD_Train.csv`
- `Contenue Memoire/Datasets/NSL_KDD_Test.csv`
- `Contenue Memoire/Intrusion Detection Model Based on Improved Transformer.pdf`

## Environment

Recommended:
- Windows 10/11
- Python 3.11
- NVIDIA GPU with CUDA 12.1

Install dependencies:

```
python -m pip install numpy pandas scikit-learn imbalanced-learn
python -m pip install torch --index-url https://download.pytorch.org/whl/cu121
```

## Training (NSL-KDD)

Binary classification (as in Liu and Wu 2023):

```
python "Contenue Memoire/train_nsl_kdd.py" \
  --train "Contenue Memoire/Datasets/NSL_KDD_Train.csv" \
  --test "Contenue Memoire/Datasets/NSL_KDD_Test.csv" \
  --mode binary --use-sae --use-sampling --use-focal
```

Multi-class classification with two-stage learning:

```
python "Contenue Memoire/train_nsl_kdd.py" \
  --train "Contenue Memoire/Datasets/NSL_KDD_Train.csv" \
  --test "Contenue Memoire/Datasets/NSL_KDD_Test.csv" \
  --mode multiclass --two-stage --use-sae --use-sampling --use-focal
```

## Notes

- The script prints training progress, validation metrics, and final test metrics.
- GPU usage depends on batch size and CUDA availability.

## Citation

Liu, Y.; Wu, L. Intrusion Detection Model Based on Improved Transformer.
Applied Sciences, 2023, 13, 6251. https://doi.org/10.3390/app13106251

The included PDF is the open access article distributed under CC BY 4.0.
