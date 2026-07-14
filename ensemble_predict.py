# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:29:27 2026

@author: zzulk
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config import IMAGE_SIZE, MODEL_DIR, RESULT_DIR


# ============================================================
# USER SETTINGS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

IMAGE_PATH = BASE_DIR / "test_images" / "sample.png"

MODEL_PATHS = [
    MODEL_DIR / "resnet18_fold_1.pth",
    MODEL_DIR / "resnet18_fold_2.pth",
    MODEL_DIR / "resnet18_fold_3.pth",
    MODEL_DIR / "resnet18_fold_4.pth",
    MODEL_DIR / "resnet18_fold_5.pth",
]


# ============================================================
# IMAGE TRANSFORM
# ============================================================

def create_transform():
    return transforms.Compose(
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


# ============================================================
# LOAD ONE MODEL
# ============================================================

def load_model(
    model_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str]]:

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model tidak dijumpai:\n{model_path}"
        )

    checkpoint = torch.load(
        model_path,
        map_location=device,
        weights_only=False,
    )

    class_names = checkpoint["class_names"]

    model = models.resnet18(weights=None)

    number_of_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(
            number_of_features,
            len(class_names),
        ),
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.to(device)
    model.eval()

    return model, class_names


# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

def ensemble_predict(
    image_path: Path,
    model_paths: list[Path],
) -> None:

    if not image_path.exists():
        raise FileNotFoundError(
            f"Gambar ujian tidak dijumpai:\n{image_path}"
        )

    RESULT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 65)
    print("POLYMER FAILURE ENSEMBLE PREDICTION")
    print("=" * 65)

    print("Device :", device)
    print("Image  :", image_path.name)
    print("Models :", len(model_paths))

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = create_transform()

    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor = input_tensor.to(device)

    all_probabilities = []
    fold_predictions = []
    class_names = None

    for fold_number, model_path in enumerate(
        model_paths,
        start=1,
    ):

        model, current_class_names = load_model(
            model_path=model_path,
            device=device,
        )

        if class_names is None:
            class_names = current_class_names

        elif class_names != current_class_names:
            raise ValueError(
                "Susunan class_names tidak sama "
                "antara model fold."
            )

        with torch.no_grad():
            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )[0]

        probability_values = (
            probabilities
            .cpu()
            .numpy()
        )

        all_probabilities.append(
            probability_values
        )

        fold_predicted_index = int(
            np.argmax(probability_values)
        )

        fold_predicted_class = class_names[
            fold_predicted_index
        ]

        fold_confidence = probability_values[
            fold_predicted_index
        ]

        fold_predictions.append(
            {
                "fold": fold_number,
                "predicted_class": fold_predicted_class,
                "confidence": fold_confidence,
            }
        )

        print(
            f"Fold {fold_number}: "
            f"{fold_predicted_class:<12} "
            f"{fold_confidence * 100:>6.2f}%"
        )

        del model

        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    probability_matrix = np.vstack(
        all_probabilities
    )

    mean_probabilities = np.mean(
        probability_matrix,
        axis=0,
    )

    probability_std = np.std(
        probability_matrix,
        axis=0,
    )

    predicted_index = int(
        np.argmax(mean_probabilities)
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = mean_probabilities[
        predicted_index
    ]

    agreement_count = sum(
        prediction["predicted_class"]
        == predicted_class
        for prediction in fold_predictions
    )

    agreement_percentage = (
        agreement_count / len(fold_predictions)
    ) * 100

    sorted_indices = np.argsort(
        mean_probabilities
    )[::-1]

    print("\n" + "=" * 65)
    print("ENSEMBLE RESULT")
    print("=" * 65)

    print(
        f"Predicted class : {predicted_class}"
    )

    print(
        f"Mean confidence : {confidence * 100:.2f}%"
    )

    print(
        f"Model agreement : "
        f"{agreement_count}/{len(model_paths)} "
        f"({agreement_percentage:.0f}%)"
    )

    print("\nMean class probabilities")
    print("-" * 65)

    for index in sorted_indices:
        print(
            f"{class_names[index]:<15}: "
            f"{mean_probabilities[index] * 100:>7.2f}% "
            f"± {probability_std[index] * 100:.2f}%"
        )

    save_ensemble_figure(
        image=image,
        class_names=class_names,
        mean_probabilities=mean_probabilities,
        probability_std=probability_std,
        predicted_class=predicted_class,
        confidence=confidence,
        agreement_count=agreement_count,
        number_of_models=len(model_paths),
        image_path=image_path,
    )


# ============================================================
# SAVE RESULT FIGURE
# ============================================================

def save_ensemble_figure(
    image: Image.Image,
    class_names: list[str],
    mean_probabilities: np.ndarray,
    probability_std: np.ndarray,
    predicted_class: str,
    confidence: float,
    agreement_count: int,
    number_of_models: int,
    image_path: Path,
) -> None:

    sorted_indices = np.argsort(
        mean_probabilities
    )

    sorted_class_names = [
        class_names[index]
        for index in sorted_indices
    ]

    sorted_probabilities = (
        mean_probabilities[
            sorted_indices
        ] * 100
    )

    sorted_std = (
        probability_std[
            sorted_indices
        ] * 100
    )

    plt.figure(figsize=(11, 5))

    plt.subplot(1, 2, 1)

    plt.imshow(image)

    plt.title(
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence * 100:.2f}%\n"
        f"Agreement: "
        f"{agreement_count}/{number_of_models}"
    )

    plt.axis("off")

    plt.subplot(1, 2, 2)

    plt.barh(
        sorted_class_names,
        sorted_probabilities,
        xerr=sorted_std,
        capsize=4,
    )

    plt.xlabel("Mean probability (%)")
    plt.ylabel("Failure class")
    plt.title("Five-Fold Ensemble Probabilities")
    plt.xlim(0, 105)

    for position, probability in enumerate(
        sorted_probabilities
    ):
        plt.text(
            min(probability + 1, 101),
            position,
            f"{probability:.1f}%",
            va="center",
        )

    plt.tight_layout()

    output_path = (
        RESULT_DIR
        / f"ensemble_prediction_{image_path.stem}.png"
    )

    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
    )

    plt.show()

    print("\nResult saved to:")
    print(output_path)


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    ensemble_predict(
        image_path=IMAGE_PATH,
        model_paths=MODEL_PATHS,
    )