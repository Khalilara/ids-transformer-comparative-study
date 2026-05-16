import argparse
import time
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import LabelEncoder
from torch import nn
from torch.utils.data import DataLoader

from liu_wu_transformer import (
    ModelConfig,
    NSLKDDTabularDataset,
    TabularTransformerIDS,
    build_optimizer,
)

try:
    from imblearn.over_sampling import BorderlineSMOTE
except Exception:
    BorderlineSMOTE = None


FEATURE_COLUMNS = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]

CATEGORICAL_COLS = ["protocol_type", "service", "flag"]


class MinMaxPreprocessor:
    """One-hot + min-max normalization (Liu & Wu 2023)."""

    def __init__(self, categorical_cols: List[str]):
        self.categorical_cols = categorical_cols
        self.numeric_cols: List[str] = []
        self.mins: pd.Series | None = None
        self.maxs: pd.Series | None = None
        self.dummy_columns: List[str] = []

    def fit(self, df: pd.DataFrame) -> "MinMaxPreprocessor":
        self.numeric_cols = [c for c in df.columns if c not in self.categorical_cols]
        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        self.dummy_columns = dummies.columns.tolist()

        numeric = df[self.numeric_cols]
        self.mins = numeric.min()
        self.maxs = numeric.max()
        return self

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        if self.mins is None or self.maxs is None:
            raise RuntimeError("Preprocessor must be fitted before transform.")

        dummies = pd.get_dummies(df[self.categorical_cols], drop_first=False)
        dummies = dummies.reindex(columns=self.dummy_columns, fill_value=0)

        numeric = df[self.numeric_cols]
        denom = (self.maxs - self.mins).replace(0, 1.0)
        numeric = (numeric - self.mins) / denom

        features = pd.concat([numeric, dummies], axis=1)
        return features.to_numpy(dtype=np.float32)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


class StackedAutoEncoder(nn.Module):
    """Simple SAE for dimensionality reduction (Liu & Wu 2023)."""

    def __init__(self, input_dim: int, hidden_dim: int):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, max(hidden_dim * 2, hidden_dim)),
            nn.ReLU(),
            nn.Linear(max(hidden_dim * 2, hidden_dim), hidden_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim, max(hidden_dim * 2, hidden_dim)),
            nn.ReLU(),
            nn.Linear(max(hidden_dim * 2, hidden_dim), input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)


class FocalLoss(nn.Module):
    """Focal loss for imbalanced data (Liu & Wu 2023)."""

    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma
        self.ce = nn.CrossEntropyLoss(reduction="none")

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logp = -self.ce(logits, targets)
        p = torch.exp(logp)
        loss = -((1 - p) ** self.gamma) * logp
        return loss.mean()


def load_nsl_kdd(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, header=None)
    if df.shape[1] == len(FEATURE_COLUMNS) + 2:
        df = df.iloc[:, :-1]
    if df.shape[1] != len(FEATURE_COLUMNS) + 1:
        raise ValueError(f"Unexpected column count: {df.shape[1]}")

    df.columns = FEATURE_COLUMNS + ["label"]
    return df


def build_labels(labels: pd.Series, mode: str) -> Tuple[np.ndarray, List[str]]:
    if mode == "binary":
        mapped = labels.apply(lambda x: "normal" if x == "normal" else "attack")
        classes = ["attack", "normal"]
        le = LabelEncoder().fit(classes)
        return le.transform(mapped), classes

    le = LabelEncoder().fit(labels)
    return le.transform(labels), list(le.classes_)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, average="weighted", zero_division=0),
        "recall": recall_score(y_true, y_pred, average="weighted", zero_division=0),
        "f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
    }


def knn_under_sample(X: np.ndarray, y: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """KNN under-sampling for majority class (Liu & Wu 2023)."""

    majority = 0
    if np.sum(y == 0) < np.sum(y == 1):
        majority = 1

    nn = NearestNeighbors(n_neighbors=k + 1, algorithm="auto").fit(X)
    keep_mask = np.ones(len(X), dtype=bool)

    for i in range(len(X)):
        if y[i] != majority:
            continue
        _, idx = nn.kneighbors(X[i].reshape(1, -1), return_distance=True)
        idx = idx.flatten()[1:]
        same = np.sum(y[idx] == majority)
        if same < (k // 2 + 1):
            keep_mask[i] = False

    return X[keep_mask], y[keep_mask]


def borderline_smote_simple(X: np.ndarray, y: np.ndarray, k: int = 5) -> Tuple[np.ndarray, np.ndarray]:
    """Simple Borderline-SMOTE fallback if imblearn is unavailable."""

    minority = 0
    if np.sum(y == 0) > np.sum(y == 1):
        minority = 1

    X_min = X[y == minority]
    X_maj = X[y != minority]
    target = len(X_maj)
    if len(X_min) >= target:
        return X, y

    nn_all = NearestNeighbors(n_neighbors=k + 1).fit(X)
    nn_min = NearestNeighbors(n_neighbors=k + 1).fit(X_min)

    danger_idx = []
    for i, x in enumerate(X_min):
        _, idx = nn_all.kneighbors(x.reshape(1, -1), return_distance=True)
        idx = idx.flatten()[1:]
        maj_count = np.sum(y[idx] != minority)
        if maj_count == k:
            continue
        if maj_count >= (k // 2 + 1):
            danger_idx.append(i)

    if not danger_idx:
        return X, y

    synth = []
    needed = target - len(X_min)
    rng = np.random.default_rng(42)
    for _ in range(needed):
        base_i = rng.choice(danger_idx)
        base = X_min[base_i]
        _, idx = nn_min.kneighbors(base.reshape(1, -1), return_distance=True)
        neigh_i = rng.choice(idx.flatten()[1:])
        neigh = X_min[neigh_i]
        gap = rng.random()
        synth.append(base + gap * (neigh - base))

    X_new = np.vstack([X, np.array(synth, dtype=np.float32)])
    y_new = np.concatenate([y, np.full(len(synth), minority, dtype=y.dtype)])
    return X_new, y_new


def hybrid_sampling(X: np.ndarray, y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """KNN under-sampling + Borderline-SMOTE over-sampling (Liu & Wu 2023)."""

    print("[Sampling] KNN under-sampling...", flush=True)
    X_u, y_u = knn_under_sample(X, y, k=5)
    print(f"[Sampling] After under-sampling: {len(X_u)} samples", flush=True)
    if BorderlineSMOTE is not None:
        print("[Sampling] Borderline-SMOTE over-sampling...", flush=True)
        smote = BorderlineSMOTE()
        X_s, y_s = smote.fit_resample(X_u, y_u)
        print(f"[Sampling] After over-sampling: {len(X_s)} samples", flush=True)
        return X_s.astype(np.float32), y_s
    print("[Sampling] Borderline-SMOTE fallback...", flush=True)
    return borderline_smote_simple(X_u, y_u, k=5)


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    running = 0.0
    for features, labels in loader:
        features = features.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        logits = model(features)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        running += loss.item() * features.size(0)
    return running / len(loader.dataset)


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Dict[str, float]:
    model.eval()
    all_labels = []
    all_preds = []
    with torch.no_grad():
        for features, labels in loader:
            features = features.to(device)
            logits = model(features)
            preds = torch.argmax(logits, dim=1).cpu().numpy()
            all_preds.append(preds)
            all_labels.append(labels.numpy())

    y_true = np.concatenate(all_labels)
    y_pred = np.concatenate(all_preds)
    return compute_metrics(y_true, y_pred)


def fit_sae(
    X: np.ndarray,
    hidden_dim: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> StackedAutoEncoder:
    print(
        f"[SAE] Training SAE: input_dim={X.shape[1]} hidden_dim={hidden_dim} epochs={epochs}",
        flush=True,
    )
    sae = StackedAutoEncoder(X.shape[1], hidden_dim)
    sae.to(device)
    loader = DataLoader(
        torch.tensor(X, dtype=torch.float32), batch_size=batch_size, shuffle=True
    )
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    for epoch in range(1, epochs + 1):
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = sae(batch)
            loss = criterion(recon, batch)
            loss.backward()
            optimizer.step()
        if epoch == 1 or epoch == epochs or epoch % 5 == 0:
            print(f"[SAE] Epoch {epoch}/{epochs} loss={loss.item():.4f}", flush=True)
    return sae


def encode_sae(sae: StackedAutoEncoder, X: np.ndarray, device: torch.device) -> np.ndarray:
    sae.eval()
    with torch.no_grad():
        data = torch.tensor(X, dtype=torch.float32).to(device)
        z = sae.encode(data).cpu().numpy()
    return z


def augment_with_predictions(
    model: nn.Module, X: np.ndarray, device: torch.device
) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(X, dtype=torch.float32).to(device))
        probs = torch.softmax(logits, dim=1).cpu().numpy()
    attack_prob = probs[:, 0:1]
    return np.concatenate([X, attack_prob], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--mode", choices=["binary", "multiclass"], default="binary")
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use-sae", action="store_true")
    parser.add_argument("--sae-dim", type=int, default=35)
    parser.add_argument("--sae-epochs", type=int, default=10)
    parser.add_argument("--use-sampling", action="store_true")
    parser.add_argument("--use-focal", action="store_true")
    parser.add_argument("--two-stage", action="store_true")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("[Data] Loading datasets...", flush=True)
    train_df = load_nsl_kdd(args.train)
    test_df = load_nsl_kdd(args.test)
    print(
        f"[Data] Train samples: {len(train_df)} | Test samples: {len(test_df)}",
        flush=True,
    )

    print("[Data] Preprocessing (one-hot + min-max)...", flush=True)
    preprocessor = MinMaxPreprocessor(categorical_cols=CATEGORICAL_COLS)
    X_train = preprocessor.fit_transform(train_df[FEATURE_COLUMNS])
    X_test = preprocessor.transform(test_df[FEATURE_COLUMNS])
    print(f"[Data] Feature dimension: {X_train.shape[1]}", flush=True)

    y_train, classes = build_labels(train_df["label"], args.mode)
    y_test, _ = build_labels(test_df["label"], args.mode)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Device] Using device: {device}", flush=True)

    if args.use_sae:
        sae = fit_sae(X_train, args.sae_dim, args.sae_epochs, args.batch, device)
        X_train = encode_sae(sae, X_train, device)
        X_test = encode_sae(sae, X_test, device)
        print(f"[SAE] Encoded dimension: {X_train.shape[1]}", flush=True)

    if args.use_sampling:
        X_train, y_train = hybrid_sampling(X_train, y_train)

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.1, random_state=args.seed, stratify=y_train
    )

    def run_stage(
        X_tr: np.ndarray, y_tr: np.ndarray, X_v: np.ndarray, y_v: np.ndarray, num_classes: int
    ) -> Tuple[TabularTransformerIDS, Dict[str, float]]:
        print(
            f"[Train] Stage start: samples={len(X_tr)} val={len(X_v)} classes={num_classes}",
            flush=True,
        )
        train_ds = NSLKDDTabularDataset(X_tr, y_tr)
        val_ds = NSLKDDTabularDataset(X_v, y_v)
        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False)

        config = ModelConfig()
        model = TabularTransformerIDS(X_tr.shape[1], num_classes, config)
        optimizer = build_optimizer(model, config)
        criterion = FocalLoss() if args.use_focal else nn.CrossEntropyLoss()
        model.to(device)

        for epoch in range(1, args.epochs + 1):
            loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
            val_metrics = evaluate(model, val_loader, device)
            print(
                f"Epoch {epoch}: loss={loss:.4f} "
                f"val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_metrics['f1']:.4f}"
            )
            print("[Train] Epoch done", flush=True)
        return model, val_metrics

    start_time = time.time()

    if args.mode == "multiclass" and args.two_stage:
        print("[Train] Two-stage learning enabled", flush=True)
        # Stage 1: binary
        y_train_bin, _ = build_labels(train_df["label"], "binary")
        y_test_bin, _ = build_labels(test_df["label"], "binary")
        if args.use_sae:
            y_train_bin = y_train_bin[: len(X_train)]

        X_tr_bin, X_v_bin, y_tr_bin, y_v_bin = train_test_split(
            X_train, y_train_bin, test_size=0.1, random_state=args.seed, stratify=y_train_bin
        )
        model_bin, _ = run_stage(X_tr_bin, y_tr_bin, X_v_bin, y_v_bin, 2)

        X_train_aug = augment_with_predictions(model_bin, X_train, device)
        X_test_aug = augment_with_predictions(model_bin, X_test, device)

        X_tr, X_v, y_tr, y_v = train_test_split(
            X_train_aug, y_train, test_size=0.1, random_state=args.seed, stratify=y_train
        )
        model_mc, _ = run_stage(X_tr, y_tr, X_v, y_v, len(classes))

        test_ds = NSLKDDTabularDataset(X_test_aug, y_test)
        test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)
        test_metrics = evaluate(model_mc, test_loader, device)
    else:
        model, _ = run_stage(X_train, y_train, X_val, y_val, len(classes))
        test_ds = NSLKDDTabularDataset(X_test, y_test)
        test_loader = DataLoader(test_ds, batch_size=args.batch, shuffle=False)
        test_metrics = evaluate(model, test_loader, device)

    train_time = time.time() - start_time
    print("Test metrics:")
    print(test_metrics)
    print(f"Training time (s): {train_time:.2f}")


if __name__ == "__main__":
    main()
