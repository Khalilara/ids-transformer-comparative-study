import math
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader


@dataclass
# Regroupe les hyperparamètres principaux du Transformer Liu-Wu.
class ModelConfig:
    d_model: int = 128
    num_layers: int = 2
    num_heads: int = 4
    dropout: float = 0.1
    lr: float = 1e-3


# Ancien préprocesseur z-score conservé pour tests, remplacé par min-max dans le pipeline final.
class NSLKDDPreprocessor:
    """Preprocess NSL-KDD tabular features: one-hot categorical + z-score normalization.

    Note: Liu & Wu 2023 use min-max normalization; this implementation uses z-score
    normalization as requested while keeping the rest of the pipeline consistent.
    """

    # Initialise les colonnes catégorielles et les statistiques apprises ensuite.
    def __init__(self, categorical_cols: List[str]):
        self.categorical_cols = categorical_cols
        self.numeric_cols: List[str] = []
        self.means: pd.Series | None = None
        self.stds: pd.Series | None = None
        self.dummy_columns: List[str] = []

    # Apprend les colonnes one-hot et les statistiques numériques sur le train.
    def fit(self, df: pd.DataFrame) -> "NSLKDDPreprocessor":
        self.numeric_cols = [c for c in df.columns if c not in self.categorical_cols]
        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        self.dummy_columns = dummies.columns.tolist()

        numeric = df[self.numeric_cols]
        self.means = numeric.mean()
        self.stds = numeric.std().replace(0, 1.0)
        return self

    # Transforme un dataframe en matrice numérique prête pour le modèle.
    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.means is None or self.stds is None:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        dummies = dummies.reindex(columns=self.dummy_columns, fill_value=0)

        numeric = df[self.numeric_cols]
        numeric = (numeric - self.means) / self.stds  # z-score normalization

        features = pd.concat([numeric, dummies], axis=1)
        return features.to_numpy(dtype=np.float32)

    # Raccourci utilisé quand on veut ajuster puis transformer le même dataframe.
    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


# Emballe les features et labels NumPy dans un Dataset PyTorch.
class NSLKDDTabularDataset(Dataset):
    # Convertit les matrices en tenseurs PyTorch typés.
    def __init__(self, features: np.ndarray, labels: np.ndarray):
        self.features = torch.tensor(features, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)

    # Donne la taille du dataset au DataLoader.
    def __len__(self) -> int:
        return self.features.shape[0]

    # Retourne un exemple et son label pour un index donné.
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.features[idx], self.labels[idx]


# Projette chaque feature scalaire dans l'espace vectoriel du Transformer.
class FeatureEmbedding(nn.Module):
    """Project each scalar feature to d_model.

    Liu & Wu 2023 use a linear projection to map tabular features into the model space.
    """

    # Définit la projection linéaire 1 -> d_model.
    def __init__(self, d_model: int):
        super().__init__()
        self.proj = nn.Linear(1, d_model)

    # Transforme (batch, features) en (batch, features, d_model).
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_features)
        x = x.unsqueeze(-1)  # (batch, num_features, 1)
        return self.proj(x)  # (batch, num_features, d_model)


# Ajoute une information de position pour distinguer les features entre elles.
class TabularPositionalEncoding(nn.Module):
    """Improved positional encoding for tabular features (Liu & Wu 2023).

    The article sets pos = 1 and uses the feature index i to encode positional information.
    We compute a 2D sinusoid per feature index and linearly project it to d_model.
    """

    # Prépare l'encodage sinusoïdal et sa projection vers d_model.
    def __init__(self, num_features: int, d_model: int):
        super().__init__()
        self.num_features = num_features
        self.d_model = d_model
        self.register_buffer("pe_base", self._build_base())
        self.proj = nn.Linear(2, d_model)

    # Construit la base sin/cos utilisée comme position tabulaire.
    def _build_base(self) -> torch.Tensor:
        dx = max(self.num_features, 1)
        idx = torch.arange(0, self.num_features, dtype=torch.float32)
        denom = torch.pow(10000.0, (2.0 * idx) / dx)
        pe = torch.stack([torch.sin(1.0 / denom), torch.cos(1.0 / denom)], dim=-1)
        return pe  # (num_features, 2)

    # Ajoute l'encodage de position aux embeddings de features.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, num_features, d_model)
        pe = self.proj(self.pe_base)  # (num_features, d_model)
        return x + pe.unsqueeze(0)


# Bloc d'attention qui apprend les relations entre features d'un même flow.
class MultiHeadSelfAttention(nn.Module):
    """Multi-head self-attention block (Vaswani et al. 2017)."""

    # Configure l'attention multi-têtes et le dropout associé.
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.dropout = nn.Dropout(dropout)

    # Applique self-attention avec requêtes, clés et valeurs identiques.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out, _ = self.attn(x, x, x, need_weights=False)
        return self.dropout(attn_out)


# Réseau dense appliqué après l'attention dans chaque couche encodeur.
class FeedForward(nn.Module):
    """Position-wise feed-forward network (Vaswani et al. 2017)."""

    # Définit le MLP interne du bloc Transformer.
    def __init__(self, d_model: int, dropout: float):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, d_model * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 4, d_model),
            nn.Dropout(dropout),
        )

    # Applique le MLP position-wise à chaque token.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# Couche Transformer complète : attention, MLP et normalisations résiduelles.
class EncoderLayer(nn.Module):
    """Transformer encoder layer (Vaswani et al. 2017, Liu & Wu 2023)."""

    # Assemble attention, feed-forward et LayerNorm.
    def __init__(self, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadSelfAttention(d_model, num_heads, dropout)
        self.ffn = FeedForward(d_model, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

    # Fait passer les tokens dans attention puis feed-forward avec résidus.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.norm1(x + self.self_attn(x))
        x = self.norm2(x + self.ffn(x))
        return x


# Empile plusieurs couches encodeur pour former le cœur du modèle.
class TransformerEncoder(nn.Module):
    """Stacked encoder layers (Liu & Wu 2023)."""

    # Crée la liste des couches encodeur identiques.
    def __init__(self, num_layers: int, d_model: int, num_heads: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, dropout) for _ in range(num_layers)]
        )

    # Applique les couches encodeur les unes après les autres.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
        return x


# Transforme la sortie Transformer en logits de classe.
class ClassificationHead(nn.Module):
    """Classification head for binary or multi-class tasks (Liu & Wu 2023)."""

    # Définit la couche finale adaptée au nombre de classes.
    def __init__(self, d_model: int, num_classes: int):
        super().__init__()
        self.fc = nn.Linear(d_model, num_classes)

    # Moyenne les tokens puis prédit la classe.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Mean pooling over feature tokens
        pooled = x.mean(dim=1)
        return self.fc(pooled)


# Modèle complet : embedding, position, encodeur Transformer et classification.
class TabularTransformerIDS(nn.Module):
    """Improved Transformer for intrusion detection (Liu & Wu 2023)."""

    # Assemble toutes les briques du Transformer tabulaire.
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

    # Décrit le passage complet des features jusqu'aux logits.
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.embedding(x)
        x = self.positional(x)
        x = self.encoder(x)
        return self.classifier(x)


# Crée l'optimiseur Adam utilisé pour entraîner le modèle.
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
