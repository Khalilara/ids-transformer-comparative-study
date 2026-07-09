import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


@dataclass
class ModelConfig:
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    lr: float = 1e-3


class NSLKDDPreprocessor:
    """Preprocess NSL-KDD tabular features: one-hot categorical + z-score normalization.

    Note: Liu & Wu 2023 use min-max normalization; this implementation uses z-score
    normalization as requested while keeping the rest of the pipeline consistent.
    """

    def __init__(self, categorical_cols: List[str]):
        self.categorical_cols = categorical_cols
        self.numeric_cols: List[str] = []
        self.means: pd.Series | None = None
        self.stds: pd.Series | None = None
        self.dummy_columns: List[str] = []

    def fit(self, df: pd.DataFrame) -> "NSLKDDPreprocessor":
        self.numeric_cols = [c for c in df.columns if c not in self.categorical_cols]
        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        self.dummy_columns = dummies.columns.tolist()

        numeric = df[self.numeric_cols]
        self.means = numeric.mean()
        self.stds = numeric.std().replace(0, 1.0)
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.means is None or self.stds is None:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        dummies = dummies.reindex(columns=self.dummy_columns, fill_value=0)

        numeric = df[self.numeric_cols]
        numeric = (numeric - self.means) / self.stds  # z-score normalization

        features = pd.concat([numeric, dummies], axis=1)
        return features.to_numpy(dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


class NSLKDDTabularDataset(Dataset):
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.features.shape[0]

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


class FeatureEmbedding(nn.Module):
    """Project each scalar feature to d_model.

    Liu & Wu 2023 use a linear projection to map tabular features into the model space.
    """

    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(1, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_features)
        x = x.unsqueeze(-1)  # (batch, num_features, 1)
        return self.proj(x)  # (batch, num_features, d_model)


class TabularPositionalEncoding(nn.Module):
    """Improved positional encoding for tabular features (Liu & Wu 2023).

    The article sets pos = 1 and uses the feature index i to encode positional information.
    We compute a 2D sinusoid per feature index and linearly project it to d_model.
    """

    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.register_buffer("pe_base", self._build_base())
        self.proj = nn.Linear(2, d_model)

    def _build_base(self) -> torch.Tensor:
        dx = max(self.num_features, 1)
        idx = torch.arange(0, self.num_features, dtype=torch.float32)
        denom = torch.pow(10000.0, (2.0 * idx) / dx)
        pe = torch.stack([torch.sin(1.0 / denom), torch.cos(1.0 / denom)], dim=-1)
        return pe  # (num_features, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_features, d_model)
        pe = self.proj(self.pe_base)  # (num_features, d_model)
        return x + pe.unsqueeze(0)


class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention block (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        return self.dropout(attn_out)


class FeedForward(nn.Module):
    """Position-wise feed-forward network (Vaswani et al. 2017)."""

    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class EncoderLayer(nn.Module):
    """Transformer encoder layer (Vaswani et al. 2017, Liu & Wu 2023)."""

    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x))
        x = self.norm2(x + self.ffn(x))
        return x


class TransformerEncoder(nn.Module):
    """Stacked encoder layers (Liu & Wu 2023)."""

    def __init__(self, num_layers: int, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dropout) for _ in range(num_layers)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


class ClassificationHead(nn.Module):
    """Classification head for binary or multi-class tasks (Liu & Wu 2023)."""

    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean pooling over feature tokens
        pooled = x.mean(dim=1)
        return self.fc(pooled)


class TabularTransformerIDS(nn.Module):
    """Improved Transformer for intrusion detection (Liu & Wu 2023)."""

    def __init__(self, num_features: int, num_classes: int, config: ModelConfig):
        super().__init__()
        self.embedding = FeatureEmbedding(config.d_model)
        self.positional = TabularPositionalEncoding(num_features, config.d_model)
        self.encoder = TransformerEncoder(
            num_layers=config.num_layers,
            d_model=config.d_model,
            num_heads=config.num_heads,
            dropout=config.dropout,
        )
        self.classifier = ClassificationHead(config.d_model, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.positional(x)
        x = self.encoder(x)
        return self.classifier(x)


def build_optimizer(model: nn.Module, config: ModelConfig) -> torch.optim.Optimizer:
    """Adam optimizer with lr=0.001 as in Liu & Wu 2023."""

    return torch.optim.Adam(model.parameters(), lr=config.lr)


# Example wiring (no training loop provided by default).
if __name__ == "__main__":
    config = ModelConfig()
    num_features = 122  # adjust to the post-encoding feature count
    num_classes = 2  # set to 2 for binary or >2 for multi-class

    model = TabularTransformerIDS(num_features, num_classes, config)
    optimizer = build_optimizer(model, config)

    dummy = torch.randn(8, num_features)
    logits = model(dummy)
    print(logits.shape)
