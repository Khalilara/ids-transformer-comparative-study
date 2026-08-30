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
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader

from liu_wu_transformer import ModelConfig, NSLKDDTabularDataset, TabularTransformerIDS, build_optimizer
from train_nsl_kdd import (
    FEATURE_COLUMNS,
    MinMaxOneHotPreprocessor,
    StackedAutoEncoder,
    binary_labels,
    encode,
    fit_sae,
    load_nsl_kdd,
)

try:
    from imblearn.over_sampling import BorderlineSMOTE
    from imblearn.under_sampling import EditedNearestNeighbours
except ImportError:
    BorderlineSMOTE = None
    EditedNearestNeighbours = None


FAMILY_NAMES = ["Normal", "DoS", "Probe", "R2L", "U2R"]
ATTACK_FAMILY_NAMES = ["DoS", "Probe", "R2L", "U2R"]

DOS = {
    "back", "land", "neptune", "pod", "smurf", "teardrop", "apache2",
    "udpstorm", "processtable", "worm", "mailbomb",
}
PROBE = {
    "satan", "ipsweep", "nmap", "portsweep", "mscan", "saint",
}
R2L = {
    "guess_passwd", "ftp_write", "imap", "phf", "multihop", "warezmaster",
    "warezclient", "spy", "xlock", "xsnoop", "snmpguess", "snmpgetattack",
    "httptunnel", "sendmail", "named",
}
U2R = {
    "buffer_overflow", "loadmodule", "rootkit", "perl", "sqlattack",
    "xterm", "ps",
}


# Fonction de perte utilisée pour mieux apprendre les exemples difficiles.
class FocalLoss(nn.Module):
    # Initialise le facteur gamma qui module le poids des erreurs difficiles.
    def __init__(self, gamma: float = 2.0):
        super().__init__()
        self.gamma = gamma

    # Calcule la focal loss à partir des sorties du modèle.
    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        cross_entropy = nn.functional.cross_entropy(logits, targets, reduction="none")
        probability = torch.exp(-cross_entropy)
        return (((1 - probability) ** self.gamma) * cross_entropy).mean()


# Lit les paramètres de l'expérience deux étapes et la variante d'ablation.
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduction deux etapes Liu-Wu: binaire puis famille d'attaque."
    )
    parser.add_argument("--train", required=True)
    parser.add_argument("--test", required=True)
    parser.add_argument("--output", default="results/chapter2_two_stage")
    parser.add_argument("--variant", choices=["full", "no_sae", "no_sampling", "transformer_only"], default="full")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs-binary", type=int, default=20)
    parser.add_argument("--epochs-attack", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--sae-dim", type=int, default=35)
    parser.add_argument("--sae-epochs", type=int, default=10)
    parser.add_argument("--max-train", type=int, default=None, help="Smoke test uniquement.")
    return parser.parse_args()


# Fixe l'aléatoire pour comparer les variantes sur des conditions répétables.
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Nettoie les labels NSL-KDD en supprimant espaces et point final.
def clean_label(value: str) -> str:
    return str(value).strip().rstrip(".")


# Mappe un label d'attaque NSL-KDD vers sa famille : Normal, DoS, Probe, R2L ou U2R.
def family_label(value: str) -> int:
    label = clean_label(value)
    if label == "normal":
        return 0
    if label in DOS:
        return 1
    if label in PROBE:
        return 2
    if label in R2L:
        return 3
    if label in U2R:
        return 4
    raise ValueError(f"Famille inconnue pour l'attaque NSL-KDD: {label}")


# Convertit toute une colonne de labels en indices de familles.
def family_labels(labels: pd.Series) -> np.ndarray:
    return labels.map(family_label).astype(np.int64).to_numpy()


# Prépare les labels de l'étape 2, uniquement pour les attaques.
def attack_family_labels(labels: pd.Series) -> np.ndarray:
    values = family_labels(labels)
    if np.any(values == 0):
        raise ValueError("Le classifieur attaque ne doit recevoir aucune ligne normale.")
    return (values - 1).astype(np.int64)


# Indique si la variante expérimentale utilise le SAE.
def wants_sae(variant: str) -> bool:
    return variant in {"full", "no_sampling"}


# Indique si la variante expérimentale utilise le rééquilibrage.
def wants_sampling(variant: str) -> bool:
    return variant in {"full", "no_sae"}


# Applique ENN puis Borderline-SMOTE pour rééquilibrer l'entraînement.
def resample(values: np.ndarray, labels: np.ndarray, seed: int) -> Tuple[np.ndarray, np.ndarray]:
    if BorderlineSMOTE is None or EditedNearestNeighbours is None:
        raise RuntimeError("imbalanced-learn est requis pour le reechantillonnage.")
    values, labels = EditedNearestNeighbours(n_neighbors=5).fit_resample(values, labels)
    min_count = pd.Series(labels).value_counts().min()
    k_neighbors = max(1, min(5, int(min_count) - 1))
    values, labels = BorderlineSMOTE(random_state=seed, k_neighbors=k_neighbors).fit_resample(values, labels)
    return values.astype(np.float32), labels.astype(np.int64)


# Exécute le modèle sur un DataLoader et récupère labels réels/prédits.
def predict(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    labels, predictions = [], []
    with torch.no_grad():
        for values, target in loader:
            logits = model(values.to(device))
            predictions.append(logits.argmax(dim=1).cpu().numpy())
            labels.append(target.numpy())
    return np.concatenate(labels), np.concatenate(predictions)


# Entraîne un Transformer pour une étape donnée : binaire ou famille d'attaque.
def train_model(
    name: str,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_validation: np.ndarray,
    y_validation: np.ndarray,
    num_classes: int,
    epochs: int,
    batch_size: int,
    num_workers: int,
    device: torch.device,
    output: Path,
) -> Tuple[TabularTransformerIDS, List[Dict[str, float]]]:
    train_loader = DataLoader(
        NSLKDDTabularDataset(x_train, y_train),
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    validation_loader = DataLoader(
        NSLKDDTabularDataset(x_validation, y_validation),
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    config = ModelConfig()
    model = TabularTransformerIDS(x_train.shape[1], num_classes, config).to(device)
    optimizer = build_optimizer(model, config)
    criterion = FocalLoss()
    best_f1 = -1.0
    history: List[Dict[str, float]] = []

    for epoch in range(1, epochs + 1):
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
        average = "binary" if num_classes == 2 else "macro"
        val_f1 = f1_score(y_val, pred_val, average=average, zero_division=0)
        val_ba = balanced_accuracy_score(y_val, pred_val)
        row = {
            "epoch": epoch,
            "train_loss": total_loss / len(train_loader.dataset),
            "validation_f1": val_f1,
            "validation_balanced_accuracy": val_ba,
        }
        history.append(row)
        print(
            f"[{name}] Epoch {epoch:02d}/{epochs} loss={row['train_loss']:.4f} "
            f"val_f1={val_f1:.4f} val_ba={val_ba:.4f}",
            flush=True,
        )
        if val_f1 > best_f1:
            best_f1 = val_f1
            torch.save(model.state_dict(), output / f"{name}_model.pt")

    model.load_state_dict(torch.load(output / f"{name}_model.pt", map_location=device, weights_only=True))
    return model, history


# Combine les prédictions : normal reste normal, attaque reçoit la famille prédite.
def combine_two_stage(
    binary_predictions: np.ndarray,
    attack_predictions: np.ndarray,
) -> np.ndarray:
    combined = np.zeros_like(binary_predictions, dtype=np.int64)
    attack_positions = np.where(binary_predictions == 1)[0]
    combined[attack_positions] = attack_predictions[attack_positions] + 1
    return combined


# Calcule les métriques multiclasse utilisées dans le mémoire.
def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
    }


# Exporte prédictions, matrices, rapports et figures de l'expérience deux étapes.
def save_outputs(
    output: Path,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    binary_history: pd.DataFrame,
    attack_history: pd.DataFrame,
    final_metrics: Dict[str, float],
) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(FAMILY_NAMES))))
    pd.DataFrame(matrix, index=FAMILY_NAMES, columns=FAMILY_NAMES).to_csv(output / "confusion_matrix_family.csv")
    pd.DataFrame({"label": y_true, "prediction": y_pred}).to_csv(output / "predictions_family.csv", index=False)
    pd.DataFrame(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(FAMILY_NAMES))),
            target_names=FAMILY_NAMES,
            output_dict=True,
            zero_division=0,
        )
    ).T.to_csv(output / "classification_report_family.csv")
    binary_history.to_csv(output / "binary_history.csv", index=False)
    attack_history.to_csv(output / "attack_history.csv", index=False)

    fig, axis = plt.subplots(figsize=(6, 5))
    ConfusionMatrixDisplay(matrix, display_labels=FAMILY_NAMES).plot(
        cmap="Blues", colorbar=False, values_format="d", ax=axis
    )
    axis.set_title("Matrice de confusion multiclasse NSL-KDD")
    fig.tight_layout()
    fig.savefig(output / "confusion_matrix_family.png", dpi=200)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(binary_history["epoch"], binary_history["validation_f1"], label="F1 binaire")
    axes[0].plot(binary_history["epoch"], binary_history["validation_balanced_accuracy"], label="BA binaire")
    axes[0].set(xlabel="Epoque", ylabel="Score", ylim=(0, 1), title="Etape 1")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].plot(attack_history["epoch"], attack_history["validation_f1"], label="F1 macro attaques")
    axes[1].plot(attack_history["epoch"], attack_history["validation_balanced_accuracy"], label="BA attaques")
    axes[1].set(xlabel="Epoque", ylabel="Score", ylim=(0, 1), title="Etape 2")
    axes[1].legend()
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output / "two_stage_learning_curves.png", dpi=200)
    plt.close(fig)

    names = ["Accuracy", "Balanced acc.", "Macro F1", "Weighted F1", "Macro recall"]
    keys = ["accuracy", "balanced_accuracy", "macro_f1", "weighted_f1", "macro_recall"]
    fig, axis = plt.subplots(figsize=(8, 4))
    bars = axis.bar(names, [final_metrics[key] for key in keys], color="#2878B5")
    axis.bar_label(bars, fmt="%.3f", padding=3)
    axis.set_ylim(0, 1.08)
    axis.set_ylabel("Score")
    axis.set_title("Evaluation deux etapes sur NSL-KDD")
    axis.tick_params(axis="x", rotation=25)
    fig.tight_layout()
    fig.savefig(output / "family_metrics.png", dpi=200)
    plt.close(fig)


# Orchestration complète du pipeline deux étapes et des ablations.
def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    output = Path(args.output) / args.variant / f"seed_{args.seed}"
    output.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Initialisation] variant={args.variant} seed={args.seed} device={device}", flush=True)

    train_frame = load_nsl_kdd(args.train)
    test_frame = load_nsl_kdd(args.test)
    if args.max_train:
        train_frame = train_frame.sample(min(args.max_train, len(train_frame)), random_state=args.seed)

    train_frame, validation_frame = train_test_split(
        train_frame,
        test_size=0.1,
        random_state=args.seed,
        stratify=family_labels(train_frame["label"]),
    )

    preprocessor = MinMaxOneHotPreprocessor().fit(train_frame[FEATURE_COLUMNS])
    x_train = preprocessor.transform(train_frame[FEATURE_COLUMNS])
    x_validation = preprocessor.transform(validation_frame[FEATURE_COLUMNS])
    x_test = preprocessor.transform(test_frame[FEATURE_COLUMNS])
    y_train_binary = binary_labels(train_frame["label"])
    y_validation_binary = binary_labels(validation_frame["label"])
    y_test_binary = binary_labels(test_frame["label"])
    y_test_family = family_labels(test_frame["label"])

    sae_history: List[Dict[str, float]] = []
    if wants_sae(args.variant):
        print("[SAE] Reduction de dimension commune aux deux etapes...", flush=True)
        sae, sae_history = fit_sae(
            x_train, x_validation, args.sae_dim, args.sae_epochs,
            args.batch_size, device
        )
        x_train = encode(sae, x_train, device)
        x_validation = encode(sae, x_validation, device)
        x_test = encode(sae, x_test, device)
        torch.save(sae.state_dict(), output / "sae.pt")

    x_train_binary, y_train_binary_fit = x_train, y_train_binary
    if wants_sampling(args.variant):
        print("[Sampling] Reequilibrage de l'etape binaire...", flush=True)
        x_train_binary, y_train_binary_fit = resample(x_train_binary, y_train_binary_fit, args.seed)

    start = time.perf_counter()
    binary_model, binary_history = train_model(
        "binary",
        x_train_binary,
        y_train_binary_fit,
        x_validation,
        y_validation_binary,
        2,
        args.epochs_binary,
        args.batch_size,
        args.num_workers,
        device,
        output,
    )

    attack_train_mask = y_train_binary == 1
    attack_validation_mask = y_validation_binary == 1
    x_train_attack = x_train[attack_train_mask]
    y_train_attack = attack_family_labels(train_frame.loc[attack_train_mask, "label"])
    x_validation_attack = x_validation[attack_validation_mask]
    y_validation_attack = attack_family_labels(validation_frame.loc[attack_validation_mask, "label"])
    if wants_sampling(args.variant):
        print("[Sampling] Reequilibrage de l'etape familles d'attaques...", flush=True)
        x_train_attack, y_train_attack = resample(x_train_attack, y_train_attack, args.seed)

    attack_model, attack_history = train_model(
        "attack_family",
        x_train_attack,
        y_train_attack,
        x_validation_attack,
        y_validation_attack,
        len(ATTACK_FAMILY_NAMES),
        args.epochs_attack,
        args.batch_size,
        args.num_workers,
        device,
        output,
    )
    elapsed = time.perf_counter() - start

    test_loader_binary = DataLoader(
        NSLKDDTabularDataset(x_test, y_test_binary),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    _, binary_predictions = predict(binary_model, test_loader_binary, device)
    dummy_attack_labels = np.zeros(len(x_test), dtype=np.int64)
    test_loader_attack = DataLoader(
        NSLKDDTabularDataset(x_test, dummy_attack_labels),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
    )
    _, attack_predictions = predict(attack_model, test_loader_attack, device)
    y_pred_family = combine_two_stage(binary_predictions, attack_predictions)
    final_metrics = metrics(y_test_family, y_pred_family)
    final_metrics.update(
        {
            "seed": args.seed,
            "variant": args.variant,
            "device": str(device),
            "training_time_seconds": elapsed,
            "train_rows": int(len(train_frame)),
            "validation_rows": int(len(validation_frame)),
            "test_rows": int(len(test_frame)),
            "input_features": int(x_train.shape[1]),
            "binary_train_rows_after_sampling": int(len(x_train_binary)),
            "attack_train_rows_after_sampling": int(len(x_train_attack)),
        }
    )

    save_outputs(
        output,
        y_test_family,
        y_pred_family,
        pd.DataFrame(binary_history),
        pd.DataFrame(attack_history),
        final_metrics,
    )
    pd.DataFrame(sae_history).to_csv(output / "sae_history.csv", index=False)
    (output / "metrics.json").write_text(json.dumps(final_metrics, indent=2), encoding="utf-8")
    (output / "config.json").write_text(
        json.dumps(vars(args) | {"device": str(device), "families": FAMILY_NAMES}, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(final_metrics, indent=2))
    print(f"Resultats enregistres dans: {output.resolve()}")


if __name__ == "__main__":
    main()
