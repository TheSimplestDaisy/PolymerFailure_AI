# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:22:22 2026

@author: zzulk
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torchvision import models, transforms

from config import IMAGE_SIZE, MODEL_DIR, RESULT_DIR


def load_model(
    model_path: Path,
    device: torch.device,
) -> tuple[nn.Module, list[str]]:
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
        nn.Linear(number_of_features, len(class_names)),
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, class_names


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


class GradCAM:
    def __init__(
        self,
        model: nn.Module,
        target_layer: nn.Module,
    ) -> None:
        self.model = model
        self.target_layer = target_layer

        self.activations = None
        self.gradients = None

        self.forward_handle = (
            target_layer.register_forward_hook(
                self._save_activations
            )
        )

        self.backward_handle = (
            target_layer.register_full_backward_hook(
                self._save_gradients
            )
        )

    def _save_activations(
        self,
        module,
        inputs,
        output,
    ) -> None:
        self.activations = output.detach()

    def _save_gradients(
        self,
        module,
        grad_input,
        grad_output,
    ) -> None:
        self.gradients = grad_output[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        class_index: int,
    ) -> np.ndarray:
        self.model.zero_grad(set_to_none=True)

        output = self.model(input_tensor)

        score = output[:, class_index]
        score.backward()

        weights = self.gradients.mean(
            dim=(2, 3),
            keepdim=True,
        )

        cam = (
            weights * self.activations
        ).sum(dim=1)

        cam = torch.relu(cam)
        cam = cam.squeeze().cpu().numpy()

        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (
                cam_max - cam_min
            )
        else:
            cam = np.zeros_like(cam)

        return cam

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()


def create_overlay(
    original_image: Image.Image,
    heatmap: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    original_rgb = np.array(
        original_image.convert("RGB")
    )

    resized_heatmap = cv2.resize(
        heatmap,
        (
            original_rgb.shape[1],
            original_rgb.shape[0],
        ),
    )

    heatmap_uint8 = np.uint8(
        255 * resized_heatmap
    )

    coloured_heatmap = cv2.applyColorMap(
        heatmap_uint8,
        cv2.COLORMAP_JET,
    )

    coloured_heatmap = cv2.cvtColor(
        coloured_heatmap,
        cv2.COLOR_BGR2RGB,
    )

    overlay = cv2.addWeighted(
        original_rgb,
        0.60,
        coloured_heatmap,
        0.40,
        0,
    )

    return coloured_heatmap, overlay


def predict_with_gradcam(
    image_path: Path,
    model_path: Path,
) -> None:
    if not image_path.exists():
        raise FileNotFoundError(
            f"Image not found: {image_path}"
        )

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}"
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

    print("Device:", device)
    print("Model :", model_path.name)
    print("Image :", image_path.name)

    model, class_names = load_model(
        model_path=model_path,
        device=device,
    )

    image = Image.open(image_path).convert("RGB")

    transform = create_transform()

    input_tensor = transform(image)
    input_tensor = input_tensor.unsqueeze(0)
    input_tensor = input_tensor.to(device)

    gradcam = GradCAM(
        model=model,
        target_layer=model.layer4[-1],
    )

    with torch.enable_grad():
        outputs = model(input_tensor)

        probabilities = torch.softmax(
            outputs,
            dim=1,
        )

        predicted_index = int(
            probabilities.argmax(dim=1).item()
        )

        confidence = float(
            probabilities[
                0,
                predicted_index,
            ].item()
        )

        heatmap = gradcam.generate(
            input_tensor=input_tensor,
            class_index=predicted_index,
        )

    gradcam.close()

    predicted_class = class_names[
        predicted_index
    ]

    coloured_heatmap, overlay = create_overlay(
        original_image=image,
        heatmap=heatmap,
    )

    print("\nPrediction :", predicted_class)
    print(f"Confidence : {confidence * 100:.2f}%")

    print("\nProbabilities")

    probability_values = (
        probabilities[0]
        .detach()
        .cpu()
        .numpy()
    )

    sorted_indices = np.argsort(
        probability_values
    )[::-1]

    for index in sorted_indices:
        print(
            f"{class_names[index]:<15}: "
            f"{probability_values[index] * 100:.2f}%"
        )

    output_path = (
        RESULT_DIR
        / f"gradcam_{image_path.stem}.png"
    )

    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.imshow(image)
    plt.title("Original Image")
    plt.axis("off")

    plt.subplot(1, 3, 2)
    plt.imshow(coloured_heatmap)
    plt.title("Grad-CAM Heatmap")
    plt.axis("off")

    plt.subplot(1, 3, 3)
    plt.imshow(overlay)
    plt.title(
        f"Prediction: {predicted_class}\n"
        f"Confidence: {confidence * 100:.2f}%"
    )
    plt.axis("off")

    plt.tight_layout()
    plt.savefig(
        output_path,
        dpi=250,
        bbox_inches="tight",
    )
    plt.show()

    print("\nGrad-CAM saved to:")
    print(output_path)


def parse_arguments():
    parser = argparse.ArgumentParser(
        description=(
            "Predict polymer failure type "
            "and generate Grad-CAM."
        )
    )

    parser.add_argument(
        "--image",
        required=True,
        help="Path to the image file.",
    )

    parser.add_argument(
        "--model",
        default=str(
            MODEL_DIR / "resnet18_fold_5.pth"
        ),
        help="Path to the trained model.",
    )

    return parser.parse_args()


def main() -> None:
    arguments = parse_arguments()

    predict_with_gradcam(
        image_path=Path(arguments.image),
        model_path=Path(arguments.model),
    )


if __name__ == "__main__":
    main()