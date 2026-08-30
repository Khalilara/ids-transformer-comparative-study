import argparse
import json
import random
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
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
    from imblearn.under_sampling import EditedNearestNeighbours
except ImportError:
    BorderlineSMOTE = None
    EditedNearestNeighbours = None


FEATURE_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes", "dst_bytes",
    "land", "wrong_fragment", "urgent", "hot", "num_failed_logins",
    "logged_in", "num_compromised", "root_shell", "su_attempted", "num_root",
    "num_file_creations", "num_shells", "num_access_files",
    "num_outbound_cmds", "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate", "rerror_rate",
    "srv_rerror_rate", "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count", "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate", "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate", "dst_host_serror_rate",
    "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
]
CATEGORICAL_COLUMNS = ["protocol_type", "service", "flag"]


# Lit les paramètres de lancement : fichiers, seed, epochs et options SAE/sampling.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduction binaire Liu-Wu sur le split officiel NSL-KDD."
    )
    parser.add_argument("--train", required=True, help="Fichier KDDTrain+ ou CSV avec en-tetes.")
    parser.add_argument("--test", required=True, help="Fichier KDDTest+ ou CSV avec en-tetes.")
    parser.add_argument("--output", default="results/chapter2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sae-dim", type=int, default=35)
    parser.add_argument("--sae-epochs", type=int, default=10)
    parser.add_argument("--use-sae", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-sampling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--use-focal", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max-train", type=int, default=None, help="Smoke test uniquement.")
    return parser.parse_args()


# Fixe l'aléatoire Python, NumPy et PyTorch pour rendre une exécution répétable.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Charge NSL-KDD avec ou sans en-têtes et normalise le nom de la colonne label.
def load_nsl_kdd(path: str) -> pd.DataFrame:
    first_line = Path(path).read_text(encoding="utf-8", errors="ignore").splitlines()[0]
    has_header = first_line.lower().startswith("duration,")
    df = pd.read_csv(path, header=0 if has_header else None)

    if has_header:
        label_column = "class" if "class" in df.columns else "label"
        missing = set(FEATURE_COLUMNS) - set(df.columns)
        if missing:
            raise ValueError(f"Colonnes NSL-KDD manquantes: {sorted(missing)}")
        return df[FEATURE_COLUMNS + [label_column]].rename(columns={label_column: "label"})

    if df.shape[1] == len(FEATURE_COLUMNS) + 2:
        df = df.iloc[:, :-1]
    if df.shape[1] != len(FEATURE_COLUMNS) + 1:
        raise ValueError(f"Nombre de colonnes inattendu dans {path}: {df.shape[1]}")
    df.columns = FEATURE_COLUMNS + ["label"]
    return df


# Convertit les labels NSL-KDD en binaire : 0 pour normal, 1 pour attaque.
def binary_labels(labels: pd.Series) -> np.ndarray:
    cleaned = labels.astype(str).str.rstrip(".")
    return (cleaned != "normal").astype(np.int64).to_numpy()


# Prépare les features : normalisation min-max et encodage one-hot des variables catégorielles.
class MinMaxOneHotPreprocessor:
    # Initialise les colonnes numériques/catégorielles et les statistiques apprises au fit.
    def __init__(self) -> None:
        self.numeric_columns = [c for c in FEATURE_COLUMNS if c not in CATEGORICAL_COLUMNS]
        self.mins: pd.Series | None = None
        self.ranges: pd.Series | None = None
        self.dummy_columns: List[str] = []

    # Apprend les min/max et les colonnes one-hot uniquement sur l'entraînement.
    def fit(self, frame: pd.DataFrame) -> "MinMaxOneHotPreprocessor":
        numeric = frame[self.numeric_columns]
        self.mins = numeric.min()
        self.ranges = (numeric.max() - self.mins).replace(0, 1.0)
        self.dummy_columns = pd.get_dummies(
            frame[CATEGORICAL_COLUMNS], dtype=np.float32
        ).columns.tolist()
        return self

    # Applique le même prétraitement aux données train, validation ou test.
    def transform(self, frame: pd.DataFrame) -> np.ndarray:
        if self.mins is None or self.ranges is None:
            raise RuntimeError("Le preprocesseur doit etre ajuste avant transform().")
        numeric = (frame[self.numeric_columns] - self.mins) / self.ranges
        dummies = pd.get_dummies(
            frame[CATEGORICAL_COLUMNS], dtype=np.float32
        ).reindex(columns=self.dummy_columns, fill_value=0)
        return pd.concat([numeric, dummies], axis=1).to_numpy(dtype=np.float32)


# Réduit la dimension des features en apprenant à reconstruire l'entrée.
class StackedAutoEncoder(nn.Module):
    # Définit un encodeur compact et un décodeur de reconstruction.
    def __init__(self, input_dim: int, latent_dim: int):
        super().__init__()
        intermediate = max(latent_dim * 2, latent_dim)
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, intermediate),
            nn.ReLU(),
            nn.Linear(intermediate, latent_dim),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, intermediate),
            nn.ReLU(),
            nn.Linear(intermediate, input_dim),
        )

    # Retourne la reconstruction utilisée pour entraîner le SAE.
    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(values))


# Donne plus de poids aux exemples difficiles pour limiter l'effet du déséquilibre.
class FocalLoss(nn.Module):
    # Stocke le paramètre gamma qui règle l'accent mis sur les exemples difficiles.
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    # Calcule la focal loss à partir des logits du modèle et des vraies classes.
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = nn.functional.cross_entropy(logits, targets, reduction="none")
        probability = torch.exp(-cross_entropy)
        return (((1 - probability) ** self.gamma) * cross_entropy).mean()


# Entraîne le SAE sur les features prétraitées et suit la perte de reconstruction.
def fit_sae(
    train: np.ndarray,
    validation: np.ndarray,
    latent_dim: int,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> Tuple[StackedAutoEncoder, List[Dict[str, float]]]:
    model = StackedAutoEncoder(train.shape[1], latent_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.MSELoss()
    loader = DataLoader(torch.from_numpy(train), batch_size=batch_size, shuffle=True)
    validation_tensor = torch.from_numpy(validation).to(device)
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        total = 0.0
        for batch in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            loss = criterion(model(batch), batch)
            loss.backward()
            optimizer.step()
            total += loss.item() * len(batch)
        model.eval()
        with torch.no_grad():
            validation_loss = criterion(model(validation_tensor), validation_tensor).item()
        history.append(
            {"epoch": epoch, "train_loss": total / len(train), "validation_loss": validation_loss}
        )
        print(
            f"[SAE] Epoque {epoch:02d}/{epochs} "
            f"loss={history[-1]['train_loss']:.4f} "
            f"val_loss={validation_loss:.4f}",
            flush=True,
        )
    return model, history


# Remplace les features initiales par leur représentation latente apprise par le SAE.
def encode(model: StackedAutoEncoder, values: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    batches = []
    loader = DataLoader(torch.from_numpy(values), batch_size=4096, shuffle=False)
    with torch.no_grad():
        for batch in loader:
            batches.append(model.encoder(batch.to(device)).cpu().numpy())
    return np.concatenate(batches).astype(np.float32)


# Rééquilibre seulement l'entraînement avec ENN puis Borderline-SMOTE.
def resample_training(
    values: np.ndarray, labels: np.ndarray, seed: int
) -> Tuple[np.ndarray, np.ndarray]:
    if BorderlineSMOTE is None or EditedNearestNeighbours is None:
        raise RuntimeError(
            "imbalanced-learn est requis avec --use-sampling. "
            "Installez les dependances du fichier requirements.txt."
        )
    print(f"[Sampling] ENN sur {len(values)} observations...", flush=True)
    values, labels = EditedNearestNeighbours(n_neighbors=5).fit_resample(values, labels)
    print(f"[Sampling] Apres ENN: {len(values)} observations", flush=True)
    print("[Sampling] Borderline-SMOTE...", flush=True)
    values, labels = BorderlineSMOTE(random_state=seed).fit_resample(values, labels)
    print(f"[Sampling] Termine: {len(values)} observations", flush=True)
    return values.astype(np.float32), labels.astype(np.int64)


# Calcule les métriques utiles pour lire le compromis détection/fausses alertes.
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = matrix.ravel()
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall_tpr": recall_score(y_true, y_pred, zero_division=0),
        "specificity_tnr": tn / (tn + fp) if tn + fp else 0.0,
        "false_alarm_rate": fp / (fp + tn) if fp + tn else 0.0,
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


# Lance l'inférence par batch et renvoie les vrais labels et les prédictions.
def predict(
    model: nn.Module, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, predictions = [], []
    with torch.no_grad():
        for values, target in loader:
            output = model(values.to(device))
            predictions.append(output.argmax(dim=1).cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(labels), np.concatenate(predictions)


# Génère les courbes, la matrice de confusion et le résumé graphique du test.
def save_plots(
    output: Path,
    history: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    final_metrics: Dict[str, float],
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Entrainement")
    axes[0].plot(history["epoch"], history["validation_loss"], label="Validation")
    axes[0].set(xlabel="Epoque", ylabel="Perte", title="Evolution de la perte")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(history["epoch"], history["validation_f1"], label="F1")
    axes[1].plot(history["epoch"], history["validation_balanced_accuracy"], label="Balanced accuracy")
    axes[1].set(xlabel="Epoque", ylabel="Score", ylim=(0, 1), title="Validation")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "learning_curves.png", dpi=200)
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, labels=[0, 1], display_labels=["Normal", "Attaque"],
        cmap="Blues", colorbar=False, ax=axis
    )
    axis.set_title("Matrice de confusion - test officiel")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix.png", dpi=200)
    plt.close(fig)

    names = ["Accuracy", "Balanced acc.", "Precision", "Recall", "F1", "Specificity"]
    keys = ["accuracy", "balanced_accuracy", "precision", "recall_tpr", "f1", "specificity_tnr"]
    fig, axis = plt.subplots(figsize=(8, 4))
    bars = axis.bar(names, [final_metrics[key] for key in keys], color="#2878B5")
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.set_title("Resultats sur le test officiel NSL-KDD")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output / "test_metrics.png", dpi=200)
    plt.close(fig)


# Orchestration complète : données, preprocessing, SAE, sampling, entraînement et exports.
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.output) / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print(f"[Initialisation] Seed={args.seed} | device={device}", flush=True)
    print("[Donnees] Chargement des fichiers...", flush=True)
    train_frame = load_nsl_kdd(args.train)
    test_frame = load_nsl_kdd(args.test)
    if args.max_train:
        train_frame = train_frame.sample(
            min(args.max_train, len(train_frame)), random_state=args.seed
        )

    train_frame, validation_frame = train_test_split(
        train_frame,
        test_size=0.1,
        random_state=args.seed,
        stratify=binary_labels(train_frame["label"]),
    )
    print(
        f"[Donnees] Train={len(train_frame)} | validation={len(validation_frame)} "
        f"| test={len(test_frame)}",
        flush=True,
    )
    print("[Donnees] Encodage one-hot et normalisation...", flush=True)
    preprocessor = MinMaxOneHotPreprocessor().fit(train_frame[FEATURE_COLUMNS])
    x_train = preprocessor.transform(train_frame[FEATURE_COLUMNS])
    x_validation = preprocessor.transform(validation_frame[FEATURE_COLUMNS])
    x_test = preprocessor.transform(test_frame[FEATURE_COLUMNS])
    y_train = binary_labels(train_frame["label"])
    y_validation = binary_labels(validation_frame["label"])
    y_test = binary_labels(test_frame["label"])

    sae_history = []
    if args.use_sae:
        print("[SAE] Debut de la reduction de dimension...", flush=True)
        sae, sae_history = fit_sae(
            x_train, x_validation, args.sae_dim, args.sae_epochs,
            args.batch_size, device
        )
        x_train = encode(sae, x_train, device)
        x_validation = encode(sae, x_validation, device)
        x_test = encode(sae, x_test, device)
        torch.save(sae.state_dict(), output / "sae.pt")
        print(f"[SAE] Termine: {x_train.shape[1]} caracteristiques", flush=True)

    before_sampling = len(x_train)
    if args.use_sampling:
        x_train, y_train = resample_training(x_train, y_train, args.seed)

    train_loader = DataLoader(
        NSLKDDTabularDataset(x_train, y_train), batch_size=args.batch_size,
        shuffle=True, num_workers=args.num_workers
    )
    validation_loader = DataLoader(
        NSLKDDTabularDataset(x_validation, y_validation), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers
    )
    test_loader = DataLoader(
        NSLKDDTabularDataset(x_test, y_test), batch_size=args.batch_size,
        shuffle=False, num_workers=args.num_workers
    )

    config = ModelConfig()
    model = TabularTransformerIDS(x_train.shape[1], 2, config).to(device)
    optimizer = build_optimizer(model, config)
    criterion = FocalLoss() if args.use_focal else nn.CrossEntropyLoss()
    history = []
    best_f1 = -1.0
    start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        for values, target in train_loader:
            values, target = values.to(device), target.to(device)
            optimizer.zero_grad()
            loss = criterion(model(values), target)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(values)
        y_val, pred_val = predict(model, validation_loader, device)
        val_metrics = metrics(y_val, pred_val)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader.dataset),
            "validation_loss": np.nan,
            "validation_f1": val_metrics["f1"],
            "validation_balanced_accuracy": val_metrics["balanced_accuracy"],
        }
        model.eval()
        validation_loss = 0.0
        with torch.no_grad():
            for values, target in validation_loader:
                values, target = values.to(device), target.to(device)
                validation_loss += criterion(model(values), target).item() * len(values)
        row["validation_loss"] = validation_loss / len(validation_loader.dataset)
        history.append(row)
        print(
            f"Epoch {epoch:02d}/{args.epochs} "
            f"loss={row['train_loss']:.4f} val_f1={row['validation_f1']:.4f}",
            flush=True,
        )
        if row["validation_f1"] > best_f1:
            best_f1 = row["validation_f1"]
            torch.save(model.state_dict(), output / "model.pt")

    elapsed = time.perf_counter() - start
    model.load_state_dict(torch.load(output / "model.pt", map_location=device, weights_only=True))
    y_true, y_pred = predict(model, test_loader, device)
    final_metrics = metrics(y_true, y_pred)
    final_metrics.update(
        {
            "training_time_seconds": elapsed,
            "best_validation_f1": best_f1,
            "seed": args.seed,
            "device": str(device),
            "train_samples_before_sampling": before_sampling,
            "train_samples_after_sampling": len(x_train),
            "validation_samples": len(x_validation),
            "test_samples": len(x_test),
            "input_features": int(x_train.shape[1]),
        }
    )

    history_frame = pd.DataFrame(history)
    history_frame.to_csv(output / "history.csv", index=False)
    pd.DataFrame(sae_history).to_csv(output / "sae_history.csv", index=False)
    matrix = confusion_matrix(y_true, y_pred, labels=[0, 1])
    pd.DataFrame(
        matrix,
        index=["reel_normal", "reel_attaque"],
        columns=["predit_normal", "predit_attaque"],
    ).to_csv(output / "confusion_matrix.csv")
    pd.DataFrame({"label": y_true, "prediction": y_pred}).to_csv(
        output / "predictions.csv", index=False
    )
    (output / "metrics.json").write_text(
        json.dumps(final_metrics, indent=2), encoding="utf-8"
    )
    configuration = vars(args) | {"device": str(device), "model": vars(config)}
    (output / "config.json").write_text(
        json.dumps(configuration, indent=2), encoding="utf-8"
    )
    save_plots(output, history_frame, y_true, y_pred, final_metrics)
    print(json.dumps(final_metrics, indent=2))
    print(f"Resultats enregistres dans: {output.resolve()}")


if __name__ == "__main__":
    main()
