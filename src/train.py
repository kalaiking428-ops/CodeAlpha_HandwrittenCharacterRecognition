"""Training, evaluation, and sample export pipeline for EMNIST Handwritten Character Recognition."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

from src.config import EMNIST_BALANCED_LABELS, MODELS_DIR, REPORTS_DIR, SAMPLES_DIR
from src.download_dataset import prepare_emnist_npz
from src.model import build_char_model


class CharacterDataset(Dataset):
    """PyTorch Dataset returning (1, 28, 28) character tensors."""

    def __init__(self, images: np.ndarray, labels: np.ndarray) -> None:
        self.images = torch.from_numpy(images.astype(np.float32) / 255.0).unsqueeze(1)
        self.labels = torch.from_numpy(labels.astype(np.int64))

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.images[idx], self.labels[idx]


def _random_affine_batch(xb: torch.Tensor) -> torch.Tensor:
    """Apply vectorized random rotation (+/-10 deg), scale (0.9-1.1), and shift (+/-2 px) to a batch."""
    bsz = xb.size(0)
    angles = (torch.rand(bsz, device=xb.device) * 20.0 - 10.0) * (np.pi / 180.0)
    scales = 0.90 + torch.rand(bsz, device=xb.device) * 0.20
    tx = (torch.rand(bsz, device=xb.device) * 2.0 - 1.0) * 0.08
    ty = (torch.rand(bsz, device=xb.device) * 2.0 - 1.0) * 0.08

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales
    theta = torch.stack(
        [
            torch.stack([cos_a, -sin_a, tx], dim=1),
            torch.stack([sin_a, cos_a, ty], dim=1),
        ],
        dim=1,
    )
    grid = F.affine_grid(theta, size=xb.size(), align_corners=False)
    return F.grid_sample(xb, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total = 0
    preds_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            logits = model(xb)
            loss = criterion(logits, yb)
            total_loss += float(loss.item()) * xb.size(0)
            total += xb.size(0)
            preds_list.append(logits.argmax(dim=1).cpu().numpy())
            targets_list.append(yb.cpu().numpy())

    return total_loss / max(total, 1), np.concatenate(targets_list), np.concatenate(preds_list)


def save_plots(
    history: dict[str, list[float]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    reports_dir: Path,
) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    epochs = range(1, len(history["train_loss"]) + 1)

    axes[0].plot(epochs, history["train_loss"], label="Train Loss", linewidth=2)
    axes[0].plot(epochs, history["val_loss"], label="Val Loss", linewidth=2)
    axes[0].set_title("CNN Training & Validation Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].legend()
    axes[0].grid(alpha=0.25)

    axes[1].plot(epochs, history["train_acc"], label="Train Accuracy", linewidth=2)
    axes[1].plot(epochs, history["val_acc"], label="Val Accuracy", linewidth=2)
    axes[1].set_title("CNN Training & Validation Accuracy")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].legend()
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(reports_dir / "training_curves.png", dpi=160)
    plt.close(fig)

    # Full 47x47 normalized confusion matrix heatmap
    cm = confusion_matrix(y_true, y_pred, normalize="true")
    fig_cm, ax = plt.subplots(figsize=(14, 12))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        cbar_kws={"label": "Recall"},
        ax=ax,
    )
    ax.set_title("Normalized Confusion Matrix (EMNIST Balanced — 47 Classes)")
    ax.set_xlabel("Predicted Character")
    ax.set_ylabel("True Character")
    plt.tight_layout()
    plt.savefig(reports_dir / "confusion_matrix.png", dpi=160)
    plt.close(fig_cm)


def export_sample_images(
    test_images: np.ndarray,
    test_labels: np.ndarray,
    class_names: list[str],
    samples_dir: Path = SAMPLES_DIR,
) -> None:
    """Save held-out single character PNGs and a multi-character word image for Streamlit demo."""
    samples_dir.mkdir(parents=True, exist_ok=True)
    target_chars = ["0", "3", "7", "A", "B", "G", "e", "r"]
    char_to_idx = {ch: i for i, ch in enumerate(class_names)}

    for ch in target_chars:
        cls_id = char_to_idx[ch]
        matches = np.where(test_labels == cls_id)[0]
        if matches.size > 0:
            img = Image.fromarray(test_images[matches[0]])
            safe_name = f"lower_{ch}" if ch.islower() else ch
            img.save(samples_dir / f"sample_{safe_name}.png")

    # Stitch a multi-character test word ("AI2026") from held-out test characters
    word_chars = ["A", "I", "2", "0", "2", "6"]
    tiles: list[np.ndarray] = []
    for pos, ch in enumerate(word_chars):
        cls_id = char_to_idx[ch]
        matches = np.where(test_labels == cls_id)[0]
        pick = matches[min(pos, matches.size - 1)]
        tiles.append(test_images[pick])
        if pos < len(word_chars) - 1:
            tiles.append(np.zeros((28, 8), dtype=np.uint8))
    word_canvas = np.hstack(tiles)
    word_padded = np.pad(word_canvas, ((10, 10), (12, 12)), mode="constant", constant_values=0)
    Image.fromarray(word_padded).save(samples_dir / "sample_word_AI2026.png")


def train_pipeline(
    arch: str = "resnet_se",
    epochs: int = 8,
    batch_size: int = 256,
    lr: float = 2e-3,
    patience: int = 4,
    seed: int = 42,
) -> dict[str, object]:
    set_seed(seed)
    npz_path = prepare_emnist_npz()
    data = np.load(npz_path, allow_pickle=False)
    images: np.ndarray = data["images"]
    labels: np.ndarray = data["labels"]
    class_names: list[str] = EMNIST_BALANCED_LABELS

    idx = np.arange(len(labels))
    train_val_idx, test_idx = train_test_split(idx, test_size=0.15, stratify=labels, random_state=seed)
    train_idx, val_idx = train_test_split(
        train_val_idx, test_size=0.15 / 0.85, stratify=labels[train_val_idx], random_state=seed
    )

    print(f"Dataset split -> Train: {len(train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")
    train_ds = CharacterDataset(images[train_idx], labels[train_idx])
    val_ds = CharacterDataset(images[val_idx], labels[val_idx])
    test_ds = CharacterDataset(images[test_idx], labels[test_idx])

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=512, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=512, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training {arch.upper()} on {device} across {len(class_names)} classes...")

    model = build_char_model(arch=arch, num_classes=len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    history: dict[str, list[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    no_improve = 0

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ckpt_path = MODELS_DIR / "best_cnn.pt"

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for xb, yb in train_loader:
            xb, yb = _random_affine_batch(xb.to(device)), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()

            running_loss += float(loss.item()) * xb.size(0)
            correct += int((logits.argmax(dim=1) == yb).sum().item())
            total += xb.size(0)

        scheduler.step()
        train_loss = running_loss / max(total, 1)
        train_acc = correct / max(total, 1)

        val_loss, val_true, val_pred = evaluate(model, val_loader, criterion, device)
        val_acc = float(accuracy_score(val_true, val_pred))

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            no_improve = 0
            torch.save(
                {"model_state_dict": model.state_dict(), "class_names": class_names, "arch": arch},
                ckpt_path,
            )
        else:
            no_improve += 1
            if no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (best val acc: {best_val_acc:.4f}).")
                break

    best_ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_ckpt["model_state_dict"])

    test_loss, test_true, test_pred = evaluate(model, test_loader, criterion, device)
    test_acc = float(accuracy_score(test_true, test_pred))
    macro_f1 = float(f1_score(test_true, test_pred, average="macro"))
    weighted_f1 = float(f1_score(test_true, test_pred, average="weighted"))
    report_str = classification_report(test_true, test_pred, target_names=class_names, digits=4)

    print(f"\n=== Test Evaluation ===\nTest Accuracy: {test_acc:.4f} | Macro F1: {macro_f1:.4f}")

    joblib.dump({"class_names": class_names, "arch": arch}, MODELS_DIR / "metadata.joblib")
    (MODELS_DIR / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "classification_report.txt").write_text(report_str, encoding="utf-8")
    metrics = {
        "dataset": "EMNIST Balanced",
        "architecture": arch,
        "num_classes": len(class_names),
        "best_val_accuracy": round(best_val_acc, 4),
        "test_accuracy": round(test_acc, 4),
        "test_macro_f1": round(macro_f1, 4),
        "test_weighted_f1": round(weighted_f1, 4),
        "test_loss": round(test_loss, 4),
        "train_samples": int(len(train_idx)),
        "val_samples": int(len(val_idx)),
        "test_samples": int(len(test_idx)),
    }
    (REPORTS_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    save_plots(history, test_true, test_pred, class_names, REPORTS_DIR)
    export_sample_images(images[test_idx], labels[test_idx], class_names, SAMPLES_DIR)

    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Train CNN/ResNet-SE for Handwritten Character Recognition.")
    parser.add_argument("--arch", choices=["resnet_se", "cnn"], default="resnet_se")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--patience", type=int, default=4)
    args = parser.parse_args()
    train_pipeline(arch=args.arch, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, patience=args.patience)


if __name__ == "__main__":
    main()
