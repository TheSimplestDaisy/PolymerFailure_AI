# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:26:28 2026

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
MODEL_PATH = MODEL_DIR / "resnet18_fold_5.pth"


# ============================================================
# LOAD MODEL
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
# PREDICTION
# ============================================================

def predict_image(
    image_path: Path,
    model_path: Path,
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

    print("=" * 60)
    print("POLYMER FAILURE IMAGE PREDICTION")
    print("=" * 60)

    print("Device :", device)
    print("Model  :", model_path.name)
    print("Image  :", image_path.name)

    model, class_names = load_model(
        model_path=model_path,
        device=device,
    )

    image = Image.open(
        image_path
    ).convert("RGB")

    transform = create_transform()

    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor = input_tensor.to(device)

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

    predicted_index = int(
        np.argmax(probability_values)
    )

    predicted_class = class_names[
        predicted_index
    ]

    confidence = probability_values[
        predicted_index
    ]

    sorted_indices = np.argsort(
        probability_values
    )[::-1]

    print("\n" + "=" * 60)
    print("PREDICTION RESULT")
    print("=" * 60)

    print(
        f"Predicted class : {predicted_class}"
    )

    print(
        f"Confidence      : {confidence * 100:.2f}%"
    )

    print("\nClass probabilities")
    print("-" * 60)

    for index in sorted_indices:
        print(
            f"{class_names[index]:<15}: "
            f"{probability_values[index] * 100:>7.2f}%"
        )

    save_prediction_figure(
        image=image,
        class_names=class_names,
        probability_values=probability_values,
        predicted_class=predicted_class,
        confidence=confidence,
        image_path=image_path,
    )


# ============================================================
# SAVE RESULT
# ============================================================

def save_prediction_figure(
    image: Image.Image,
    class_names: list[str],
    probability_values: np.ndarray,
    predicted_class: str,
    confidence: float,
    image_path: Path,
) -> None:

    sorted_indices = np.argsort(
        probability_values
    )

    sorted_class_names = [
        class_names[index]
        for index in sorted_indices
    ]

    sorted_probabilities = (
        probability_values[
            sorted_indices
        ] * 100
    )

    plt.figure(figsize=(10, 5))

    plt.subplot(1, 2, 1)
    plt.imshow(image)
    plt.title(
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence * 100:.2f}%"
    )
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.barh(
        sorted_class_names,
        sorted_probabilities,
    )
    plt.xlabel("Probability (%)")
    plt.ylabel("Failure class")
    plt.title("Prediction Probabilities")
    plt.xlim(0, 100)

    for position, probability in enumerate(
        sorted_probabilities
    ):
        plt.text(
            probability + 1,
            position,
            f"{probability:.1f}%",
            va="center",
        )

    plt.tight_layout()

    output_path = (
        RESULT_DIR
        / f"prediction_{image_path.stem}.png"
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
    predict_image(
        image_path=IMAGE_PATH,
        model_path=MODEL_PATH,
    )