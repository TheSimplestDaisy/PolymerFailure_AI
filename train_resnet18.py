# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:00:23 2026

@author: zzulk
"""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import models, transforms
from torchvision.models import ResNet18_Weights
from tqdm import tqdm

from config import (
    BATCH_SIZE,
    CLASS_NAMES,
    DATASET_DIR,
    IMAGE_SIZE,
    MODEL_DIR,
    RANDOM_SEED,
    RESULT_DIR,
)


VALID_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".tif",
    ".tiff",
}

NUM_FOLDS = 5
STAGE1_EPOCHS = 10
STAGE2_EPOCHS = 15
STAGE1_LR = 1e-3
STAGE2_LR = 5e-5
WEIGHT_DECAY = 1e-4
EARLY_STOPPING_PATIENCE = 5
NUM_WORKERS = 0  # safer for Windows


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class PolymerFailureDataset(Dataset):
    def __init__(
        self,
        image_paths: list[Path],
        labels: list[int],
        transform=None,
    ) -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, index: int):
        image_path = self.image_paths[index]
        label = self.labels[index]

        with Image.open(image_path) as image:
            image = image.convert("RGB")

        if self.transform is not None:
            image = self.transform(image)

        return image, label


def collect_dataset() -> tuple[list[Path], list[int]]:
    image_paths: list[Path] = []
    labels: list[int] = []

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_folder = DATASET_DIR / class_name

        if not class_folder.exists():
            raise FileNotFoundError(
                f"Folder kelas tidak dijumpai: {class_folder}"
            )

        class_images = sorted(
            path
            for path in class_folder.iterdir()
            if path.is_file()
            and path.suffix.lower() in VALID_EXTENSIONS
        )

        if len(class_images) == 0:
            raise RuntimeError(
                f"Folder kelas kosong: {class_folder}"
            )

        image_paths.extend(class_images)
        labels.extend([class_index] * len(class_images))

    return image_paths, labels


def create_transforms():
    train_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.RandomResizedCrop(
                IMAGE_SIZE,
                scale=(0.80, 1.00),
                ratio=(0.90, 1.10),
            ),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=10),
            transforms.ColorJitter(
                brightness=0.10,
                contrast=0.15,
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    validation_transform = transforms.Compose(
        [
            transforms.Resize((256, 256)),
            transforms.CenterCrop(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225],
            ),
        ]
    )

    return train_transform, validation_transform


def create_model(number_of_classes: int) -> nn.Module:
    weights = ResNet18_Weights.DEFAULT
    model = models.resnet18(weights=weights)

    for parameter in model.parameters():
        parameter.requires_grad = False

    number_of_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(number_of_features, number_of_classes),
    )

    return model


def calculate_class_weights(
    training_labels: np.ndarray,
    number_of_classes: int,
    device: torch.device,
) -> torch.Tensor:
    classes = np.arange(number_of_classes)

    weights = compute_class_weight(
        class_weight="balanced",
        classes=classes,
        y=training_labels,
    )

    return torch.tensor(
        weights,
        dtype=torch.float32,
        device=device,
    )


def run_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    is_training = optimizer is not None

    if is_training:
        model.train()
    else:
        model.eval()

    running_loss = 0.0
    correct_predictions = 0
    total_samples = 0

    progress_bar = tqdm(
        loader,
        leave=False,
        desc="Train" if is_training else "Valid",
    )

    for images, labels in progress_bar:
        images = images.to(device)
        labels = labels.to(device)

        if is_training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_training):
            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_training:
                loss.backward()
                optimizer.step()

        predictions = outputs.argmax(dim=1)

        running_loss += loss.item() * images.size(0)
        correct_predictions += (
            predictions == labels
        ).sum().item()
        total_samples += labels.size(0)

    epoch_loss = running_loss / total_samples
    epoch_accuracy = correct_predictions / total_samples

    return epoch_loss, epoch_accuracy


def train_stage(
    model: nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    patience: int,
    stage_name: str,
) -> tuple[nn.Module, dict[str, list[float]]]:
    best_model_state = copy.deepcopy(model.state_dict())
    best_validation_loss = float("inf")
    epochs_without_improvement = 0

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "validation_loss": [],
        "validation_accuracy": [],
    }

    for epoch in range(1, epochs + 1):
        print(
            f"\n{stage_name} | Epoch {epoch}/{epochs}"
        )

        train_loss, train_accuracy = run_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
        )

        validation_loss, validation_accuracy = run_one_epoch(
            model=model,
            loader=validation_loader,
            criterion=criterion,
            optimizer=None,
            device=device,
        )

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["validation_loss"].append(validation_loss)
        history["validation_accuracy"].append(
            validation_accuracy
        )

        print(
            f"Train loss: {train_loss:.4f} | "
            f"Train accuracy: {train_accuracy:.4f}"
        )

        print(
            f"Validation loss: {validation_loss:.4f} | "
            f"Validation accuracy: {validation_accuracy:.4f}"
        )

        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_model_state = copy.deepcopy(
                model.state_dict()
            )
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            print(
                f"Early stopping triggered after "
                f"{epoch} epochs."
            )
            break

    model.load_state_dict(best_model_state)

    return model, history


def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []

    with torch.no_grad():
        for images, labels in tqdm(
            loader,
            leave=False,
            desc="Evaluation",
        ):
            images = images.to(device)
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            all_labels.extend(labels.numpy().tolist())
            all_predictions.extend(
                predictions.cpu().numpy().tolist()
            )

    return (
        np.array(all_labels),
        np.array(all_predictions),
    )


def save_training_graph(
    stage1_history: dict,
    stage2_history: dict,
    fold_number: int,
) -> None:
    train_loss = (
        stage1_history["train_loss"]
        + stage2_history["train_loss"]
    )

    validation_loss = (
        stage1_history["validation_loss"]
        + stage2_history["validation_loss"]
    )

    train_accuracy = (
        stage1_history["train_accuracy"]
        + stage2_history["train_accuracy"]
    )

    validation_accuracy = (
        stage1_history["validation_accuracy"]
        + stage2_history["validation_accuracy"]
    )

    epochs = range(1, len(train_loss) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, train_loss, label="Training loss")
    plt.plot(
        epochs,
        validation_loss,
        label="Validation loss",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Fold {fold_number}: Loss")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        RESULT_DIR / f"fold_{fold_number}_loss.png",
        dpi=200,
    )
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(
        epochs,
        train_accuracy,
        label="Training accuracy",
    )
    plt.plot(
        epochs,
        validation_accuracy,
        label="Validation accuracy",
    )
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"Fold {fold_number}: Accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(
        RESULT_DIR / f"fold_{fold_number}_accuracy.png",
        dpi=200,
    )
    plt.close()


def save_confusion_matrix(
    matrix: np.ndarray,
    fold_number: int,
) -> None:
    plt.figure(figsize=(8, 7))
    plt.imshow(matrix)
    plt.title(f"Fold {fold_number}: Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.xticks(
        range(len(CLASS_NAMES)),
        CLASS_NAMES,
        rotation=35,
        ha="right",
    )
    plt.yticks(
        range(len(CLASS_NAMES)),
        CLASS_NAMES,
    )

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(
        RESULT_DIR
        / f"fold_{fold_number}_confusion_matrix.png",
        dpi=200,
    )
    plt.close()


def main() -> None:
    set_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 70)
    print("POLYMER FAILURE CLASSIFICATION USING RESNET18")
    print("=" * 70)
    print("Device:", device)
    print("Classes:", CLASS_NAMES)

    image_paths, labels = collect_dataset()
    labels_array = np.array(labels)

    print("Total images:", len(image_paths))

    for class_index, class_name in enumerate(CLASS_NAMES):
        class_count = np.sum(labels_array == class_index)
        print(f"{class_name:<20}: {class_count}")

    train_transform, validation_transform = (
        create_transforms()
    )

    splitter = StratifiedKFold(
        n_splits=NUM_FOLDS,
        shuffle=True,
        random_state=RANDOM_SEED,
    )

    fold_metrics: list[dict] = []
    all_true_labels: list[int] = []
    all_predictions: list[int] = []

    for fold_number, (
        training_indices,
        validation_indices,
    ) in enumerate(
        splitter.split(image_paths, labels_array),
        start=1,
    ):
        print("\n" + "=" * 70)
        print(f"FOLD {fold_number}/{NUM_FOLDS}")
        print("=" * 70)

        training_paths = [
            image_paths[index]
            for index in training_indices
        ]

        training_labels = [
            labels[index]
            for index in training_indices
        ]

        validation_paths = [
            image_paths[index]
            for index in validation_indices
        ]

        validation_labels = [
            labels[index]
            for index in validation_indices
        ]

        training_dataset = PolymerFailureDataset(
            image_paths=training_paths,
            labels=training_labels,
            transform=train_transform,
        )

        validation_dataset = PolymerFailureDataset(
            image_paths=validation_paths,
            labels=validation_labels,
            transform=validation_transform,
        )

        train_loader = DataLoader(
            training_dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )

        validation_loader = DataLoader(
            validation_dataset,
            batch_size=BATCH_SIZE,
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available(),
        )

        class_weights = calculate_class_weights(
            training_labels=np.array(training_labels),
            number_of_classes=len(CLASS_NAMES),
            device=device,
        )

        print("Class weights:", class_weights.cpu().numpy())

        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

        model = create_model(
            number_of_classes=len(CLASS_NAMES)
        ).to(device)

        stage1_optimizer = torch.optim.AdamW(
            model.fc.parameters(),
            lr=STAGE1_LR,
            weight_decay=WEIGHT_DECAY,
        )

        model, stage1_history = train_stage(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            criterion=criterion,
            optimizer=stage1_optimizer,
            device=device,
            epochs=STAGE1_EPOCHS,
            patience=EARLY_STOPPING_PATIENCE,
            stage_name="Stage 1: Classifier head",
        )

        for parameter in model.layer4.parameters():
            parameter.requires_grad = True

        stage2_optimizer = torch.optim.AdamW(
            filter(
                lambda parameter: parameter.requires_grad,
                model.parameters(),
            ),
            lr=STAGE2_LR,
            weight_decay=WEIGHT_DECAY,
        )

        model, stage2_history = train_stage(
            model=model,
            train_loader=train_loader,
            validation_loader=validation_loader,
            criterion=criterion,
            optimizer=stage2_optimizer,
            device=device,
            epochs=STAGE2_EPOCHS,
            patience=EARLY_STOPPING_PATIENCE,
            stage_name="Stage 2: Fine-tuning layer4",
        )

        true_labels, predictions = evaluate_model(
            model=model,
            loader=validation_loader,
            device=device,
        )

        accuracy = accuracy_score(
            true_labels,
            predictions,
        )

        precision = precision_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )

        recall = recall_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )

        macro_f1 = f1_score(
            true_labels,
            predictions,
            average="macro",
            zero_division=0,
        )

        fold_result = {
            "fold": fold_number,
            "accuracy": accuracy,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": macro_f1,
        }

        fold_metrics.append(fold_result)
        all_true_labels.extend(true_labels.tolist())
        all_predictions.extend(predictions.tolist())

        print("\nFold metrics")
        print(json.dumps(fold_result, indent=4))

        print("\nClassification report")
        print(
            classification_report(
                true_labels,
                predictions,
                labels=list(range(len(CLASS_NAMES))),
                target_names=CLASS_NAMES,
                zero_division=0,
            )
        )

        fold_confusion_matrix = confusion_matrix(
            true_labels,
            predictions,
            labels=list(range(len(CLASS_NAMES))),
        )

        save_confusion_matrix(
            matrix=fold_confusion_matrix,
            fold_number=fold_number,
        )

        save_training_graph(
            stage1_history=stage1_history,
            stage2_history=stage2_history,
            fold_number=fold_number,
        )

        model_path = (
            MODEL_DIR
            / f"resnet18_fold_{fold_number}.pth"
        )

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": CLASS_NAMES,
                "fold": fold_number,
                "image_size": IMAGE_SIZE,
            },
            model_path,
        )

        print("Saved model:", model_path)

    metrics_dataframe = pd.DataFrame(fold_metrics)
    metrics_dataframe.to_csv(
        RESULT_DIR / "cross_validation_metrics.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("CROSS-VALIDATION SUMMARY")
    print("=" * 70)
    print(metrics_dataframe)

    print("\nMean results")
    print(
        metrics_dataframe[
            [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ]
        ].mean()
    )

    print("\nStandard deviation")
    print(
        metrics_dataframe[
            [
                "accuracy",
                "macro_precision",
                "macro_recall",
                "macro_f1",
            ]
        ].std()
    )

    overall_report = classification_report(
        all_true_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
        target_names=CLASS_NAMES,
        zero_division=0,
        output_dict=True,
    )

    pd.DataFrame(overall_report).transpose().to_csv(
        RESULT_DIR / "overall_classification_report.csv"
    )

    overall_matrix = confusion_matrix(
        all_true_labels,
        all_predictions,
        labels=list(range(len(CLASS_NAMES))),
    )

    plt.figure(figsize=(8, 7))
    plt.imshow(overall_matrix)
    plt.title("Overall 5-Fold Confusion Matrix")
    plt.xlabel("Predicted class")
    plt.ylabel("True class")
    plt.xticks(
        range(len(CLASS_NAMES)),
        CLASS_NAMES,
        rotation=35,
        ha="right",
    )
    plt.yticks(
        range(len(CLASS_NAMES)),
        CLASS_NAMES,
    )

    for row in range(overall_matrix.shape[0]):
        for column in range(overall_matrix.shape[1]):
            plt.text(
                column,
                row,
                str(overall_matrix[row, column]),
                ha="center",
                va="center",
            )

    plt.tight_layout()
    plt.savefig(
        RESULT_DIR / "overall_confusion_matrix.png",
        dpi=200,
    )
    plt.close()

    print("\nTraining completed.")
    print("Models saved in:", MODEL_DIR)
    print("Results saved in:", RESULT_DIR)


if __name__ == "__main__":
    main()