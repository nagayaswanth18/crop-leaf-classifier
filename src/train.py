import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import json
import time
from pathlib import Path

from src.dataset import get_dataloaders
from src.model import build_model

DEVICE = torch.device("cpu")
MODEL_PATH = Path("models/leaf_model.pth")
CLASSES_PATH = Path("models/class_names.json")
EPOCHS = 5

def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    max_batches: int | None = None,
) -> tuple[float, float]:
    model.train()
    model.features.eval()

    running_loss = 0.0
    correct = 0
    total = 0

    for batch_idx, (images, labels) in enumerate(loader):
        if max_batches is not None and batch_idx >= max_batches:
            break

        images, labels = images.to(DEVICE), labels.to(DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

    return running_loss / total, correct / total

@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    num_classes: int,
) -> tuple[float, float, torch.Tensor]:
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)

    for images, labels in loader:
        images, labels = images.to(DEVICE), labels.to(DEVICE)

        outputs = model(images)
        loss = criterion(outputs, labels)

        running_loss += loss.item() * images.size(0)
        preds = outputs.argmax(dim=1)
        correct += (preds == labels).sum().item()
        total += images.size(0)

        for true_label, pred_label in zip(labels.tolist(), preds.tolist()):
            confusion[true_label, pred_label] += 1

    return running_loss / total, correct / total, confusion


def print_classification_report(
    confusion: torch.Tensor, class_names: list[str]
) -> None:
    print("\nPer-class Validation Report (Best Epoch):")
    print(f"{'Class':<24} {'Prec':>7} {'Rec':>7} {'F1':>7} {'Support':>8}")
    for i, name in enumerate(class_names):
        tp = confusion[i, i].item()
        pred_total = confusion[:, i].sum().item()
        true_total = confusion[i, :].sum().item()

        precision = tp / pred_total if pred_total > 0 else 0.0
        recall = tp / true_total if true_total > 0 else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0
            else 0.0
        )
        print(f"{name:<24} {precision:>7.3f} {recall:>7.3f} {f1:>7.3f} {true_total:>8}")


if __name__ == "__main__":
    torch.manual_seed(42)
    train_loader, val_loader, class_names = get_dataloaders(batch_size=32)
    model = build_model(num_classes=len(class_names)).to(DEVICE)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.classifier[1].parameters(), lr=1e-3)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_val_acc = -1.0
    best_confusion = None

    print(f"Training on {DEVICE} for {EPOCHS} epochs...", flush=True)
    for epoch in range(1, EPOCHS + 1):
        start = time.perf_counter()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer
        )
        val_loss, val_acc, confusion = evaluate(
            model, val_loader, criterion, num_classes=len(class_names)
        )
        elapsed = time.perf_counter() - start

        print(
            f"Epoch {epoch}/{EPOCHS} ({elapsed:.1f}s) | "
            f"Train Loss: {train_loss:.4f}, Acc: {train_acc:.2%} | "
            f"Val Loss: {val_loss:.4f}, Acc: {val_acc:.2%}",
            flush=True,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_confusion = confusion.clone()
            torch.save(model.state_dict(), MODEL_PATH)
            CLASSES_PATH.write_text(
                json.dumps(class_names, indent=2), encoding="utf-8"
            )
            print(f"  -> Saved new best model ({best_val_acc:.2%})", flush=True)

    if best_confusion is not None:
        print_classification_report(best_confusion, class_names)
        print("\nConfusion Matrix (rows=actual, cols=predicted):")
        print(best_confusion)
        print(f"\nBest model saved to {MODEL_PATH} and {CLASSES_PATH}")