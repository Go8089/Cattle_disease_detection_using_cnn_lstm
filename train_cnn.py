import json
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms

from config import BASE_DIR, DEVICE, IMAGE_SIZE, MODEL_DIR, CLASS_PATH
from model import CattleCNN


DATA_DIR = BASE_DIR / "data" / "processed"
MODEL_PATH = MODEL_DIR / "cattle_cnn.pth"
HISTORY_PATH = MODEL_DIR / "cattle_cnn_history.json"
METRICS_PATH = MODEL_DIR / "cattle_cnn_metrics.json"
SEED = 42


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_loaders(batch_size):
    train_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(10),
        transforms.ColorJitter(
            brightness=0.15,
            contrast=0.15,
        ),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    evaluation_transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225],
        ),
    ])

    train_dataset = datasets.ImageFolder(
        DATA_DIR / "train",
        transform=train_transform,
    )
    val_dataset = datasets.ImageFolder(
        DATA_DIR / "val",
        transform=evaluation_transform,
    )
    test_dataset = datasets.ImageFolder(
        DATA_DIR / "test",
        transform=evaluation_transform,
    )

    if train_dataset.class_to_idx != val_dataset.class_to_idx:
        raise ValueError("Training and validation class mappings differ.")
    if train_dataset.class_to_idx != test_dataset.class_to_idx:
        raise ValueError("Training and test class mappings differ.")

    class_counts = np.bincount(
        [sample[1] for sample in train_dataset.samples],
        minlength=len(train_dataset.classes),
    )
    class_weights = 1.0 / np.maximum(class_counts, 1)
    sample_weights = [
        class_weights[target]
        for _, target in train_dataset.samples
    ]

    sampler = WeightedRandomSampler(
        weights=torch.as_tensor(sample_weights, dtype=torch.double),
        num_samples=len(sample_weights),
        replacement=True,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=torch.cuda.is_available(),
    )

    return (
        train_loader,
        val_loader,
        test_loader,
        train_dataset.classes,
        class_counts,
    )


def run_epoch(model, loader, criterion, optimizer=None):
    training = optimizer is not None
    model.train(training)

    total_loss = 0.0
    all_targets = []
    all_predictions = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, targets in loader:
            images = images.to(DEVICE)
            targets = targets.to(DEVICE)

            if training:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, targets)

            if training:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            all_targets.extend(targets.cpu().tolist())
            all_predictions.extend(outputs.argmax(dim=1).cpu().tolist())

    average_loss = total_loss / len(loader.dataset)
    accuracy = accuracy_score(all_targets, all_predictions)
    return average_loss, accuracy


def evaluate(model, loader, classes):
    model.eval()
    all_targets = []
    all_predictions = []

    with torch.inference_mode():
        for images, targets in loader:
            images = images.to(DEVICE)
            outputs = model(images)
            all_targets.extend(targets.tolist())
            all_predictions.extend(outputs.argmax(dim=1).cpu().tolist())

    report = classification_report(
        all_targets,
        all_predictions,
        labels=list(range(len(classes))),
        target_names=classes,
        output_dict=True,
        zero_division=0,
    )

    return {
        "accuracy": accuracy_score(all_targets, all_predictions),
        "precision_macro": precision_score(
            all_targets, all_predictions, average="macro", zero_division=0
        ),
        "recall_macro": recall_score(
            all_targets, all_predictions, average="macro", zero_division=0
        ),
        "f1_macro": f1_score(
            all_targets, all_predictions, average="macro", zero_division=0
        ),
        "precision_weighted": precision_score(
            all_targets, all_predictions, average="weighted", zero_division=0
        ),
        "recall_weighted": recall_score(
            all_targets, all_predictions, average="weighted", zero_division=0
        ),
        "f1_weighted": f1_score(
            all_targets, all_predictions, average="weighted", zero_division=0
        ),
        "confusion_matrix": confusion_matrix(
            all_targets,
            all_predictions,
            labels=list(range(len(classes))),
        ).tolist(),
        "class_report": report,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Train the custom CNN on cattle disease images."
    )
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    args = parser.parse_args()

    seed_everything(SEED)
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True

    (
        train_loader,
        val_loader,
        test_loader,
        classes,
        class_counts,
    ) = build_loaders(args.batch_size)

    model = CattleCNN(num_classes=len(classes)).to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=1e-4,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="max",
        factor=0.5,
        patience=2,
    )

    history = {
        "seed": SEED,
        "device": str(DEVICE),
        "epochs": [],
        "classes": classes,
        "class_counts": {
            class_name: int(class_counts[index])
            for index, class_name in enumerate(classes)
        },
    }
    best_val_accuracy = -1.0
    started_at = time.time()

    for epoch in range(1, args.epochs + 1):
        train_loss, train_accuracy = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
        )
        val_loss, val_accuracy = run_epoch(
            model,
            val_loader,
            criterion,
        )
        scheduler.step(val_accuracy)

        epoch_record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_accuracy,
            "val_loss": val_loss,
            "val_accuracy": val_accuracy,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history["epochs"].append(epoch_record)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"- train_loss={train_loss:.4f} "
            f"train_acc={train_accuracy:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_accuracy:.4f}"
        )

        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "classes": classes,
                    "image_size": IMAGE_SIZE,
                    "architecture": "CattleCNN",
                },
                MODEL_PATH,
            )

    history["duration_seconds"] = round(time.time() - started_at, 2)
    history["best_val_accuracy"] = best_val_accuracy

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True,
    )
    model.load_state_dict(checkpoint["model_state_dict"])

    test_metrics = evaluate(model, test_loader, classes)
    test_metrics["dataset"] = "test"
    test_metrics["sample_count"] = len(test_loader.dataset)

    CLASS_PATH.write_text(
        json.dumps(classes, indent=2),
        encoding="utf-8",
    )
    HISTORY_PATH.write_text(
        json.dumps(history, indent=2),
        encoding="utf-8",
    )
    METRICS_PATH.write_text(
        json.dumps(test_metrics, indent=2),
        encoding="utf-8",
    )

    print(f"Saved model: {MODEL_PATH}")
    print(f"Saved history: {HISTORY_PATH}")
    print(f"Saved metrics: {METRICS_PATH}")
    print(
        f"Test accuracy: {test_metrics['accuracy']:.4f} "
        f"macro-F1: {test_metrics['f1_macro']:.4f}"
    )


if __name__ == "__main__":
    main()
