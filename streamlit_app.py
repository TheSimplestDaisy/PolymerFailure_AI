# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 07:34:00 2026

@author: zzulk
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
import torch.nn as nn
from PIL import Image, UnidentifiedImageError
from torchvision import models, transforms

from config import IMAGE_SIZE, MODEL_DIR


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Polymer Failure AI",
    page_icon="🔬",
    layout="wide",
)


# ============================================================
# PROJECT PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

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
# MODEL CREATION
# ============================================================

def create_resnet18(number_of_classes: int) -> nn.Module:
    model = models.resnet18(weights=None)

    number_of_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=0.4),
        nn.Linear(
            number_of_features,
            number_of_classes,
        ),
    )

    return model


# ============================================================
# LOAD ENSEMBLE
# ============================================================

@st.cache_resource
def load_ensemble():
    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    loaded_models = []
    class_names = None

    for model_path in MODEL_PATHS:
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file was not found:\n{model_path}"
            )

        checkpoint = torch.load(
            model_path,
            map_location=device,
            weights_only=True,
        )

        current_class_names = checkpoint["class_names"]

        if class_names is None:
            class_names = current_class_names

        elif class_names != current_class_names:
            raise ValueError(
                "The class order is inconsistent "
                "between model checkpoints."
            )

        model = create_resnet18(
            number_of_classes=len(class_names)
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        model.to(device)
        model.eval()

        loaded_models.append(model)

    return loaded_models, class_names, device


# ============================================================
# ENSEMBLE PREDICTION
# ============================================================

def predict_ensemble(
    image: Image.Image,
    loaded_models: list[nn.Module],
    class_names: list[str],
    device: torch.device,
):
    transform = create_transform()

    input_tensor = transform(
        image.convert("RGB")
    ).unsqueeze(0)

    input_tensor = input_tensor.to(device)

    fold_probabilities = []
    fold_results = []

    for fold_number, model in enumerate(
        loaded_models,
        start=1,
    ):
        with torch.no_grad():
            outputs = model(input_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1,
            )[0]

        probability_values = (
            probabilities
            .detach()
            .cpu()
            .numpy()
        )

        fold_probabilities.append(
            probability_values
        )

        predicted_index = int(
            np.argmax(probability_values)
        )

        fold_results.append(
            {
                "Fold": fold_number,
                "Prediction": class_names[
                    predicted_index
                ],
                "Confidence (%)": round(
                    float(
                        probability_values[
                            predicted_index
                        ] * 100
                    ),
                    2,
                ),
            }
        )

    probability_matrix = np.vstack(
        fold_probabilities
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

    confidence = float(
        mean_probabilities[predicted_index]
    )

    agreement_count = sum(
        result["Prediction"] == predicted_class
        for result in fold_results
    )

    return {
        "predicted_class": predicted_class,
        "confidence": confidence,
        "agreement_count": agreement_count,
        "mean_probabilities": mean_probabilities,
        "probability_std": probability_std,
        "fold_results": fold_results,
    }


# ============================================================
# DISPLAY HELPERS
# ============================================================

def format_class_name(class_name: str) -> str:
    return class_name.replace("_", " ").title()


def confidence_message(
    confidence: float,
    agreement_count: int,
) -> tuple[str, str]:
    if confidence >= 0.80 and agreement_count >= 4:
        return (
            "High confidence",
            "The ensemble models produced a consistent prediction.",
        )

    if confidence >= 0.60 and agreement_count >= 3:
        return (
            "Moderate confidence",
            "The result is usable, but visual verification is recommended.",
        )

    return (
        "Low confidence",
        "The image may differ from the training data or contain ambiguous features.",
    )


# ============================================================
# APPLICATION HEADER
# ============================================================

st.title("🔬 Polymer Failure Classification")

st.write(
    "Upload a polymer failure image to classify it as "
    "**wear, striations, fibre, ductile, or crazing**."
)

st.caption(
    "Prediction is generated by an ensemble of five "
    "ResNet18 cross-validation models."
)


# ============================================================
# LOAD MODELS
# ============================================================

try:
    with st.spinner("Loading the five ResNet18 models..."):
        models_ensemble, class_names, device = (
            load_ensemble()
        )

except Exception as error:
    st.error(
        "The ensemble models could not be loaded."
    )

    st.exception(error)
    st.stop()


with st.sidebar:
    st.header("Model information")

    st.write("Architecture: **ResNet18**")
    st.write("Models: **5-fold ensemble**")
    st.write(f"Device: **{device}**")
    st.write(f"Input size: **{IMAGE_SIZE} × {IMAGE_SIZE}**")
    st.write(f"Classes: **{len(class_names)}**")

    st.divider()

    st.warning(
        "This model is an experimental proof of concept. "
        "Predictions should be verified by a materials expert."
    )


# ============================================================
# FILE UPLOADER
# ============================================================

uploaded_file = st.file_uploader(
    "Upload a polymer failure image",
    type=[
        "jpg",
        "jpeg",
        "png",
        "bmp",
        "tif",
        "tiff",
    ],
)


if uploaded_file is None:
    st.info(
        "Upload an image above to begin prediction."
    )

    st.stop()


# ============================================================
# READ IMAGE
# ============================================================

try:
    uploaded_image = Image.open(
        uploaded_file
    ).convert("RGB")

except (
    UnidentifiedImageError,
    OSError,
    ValueError,
) as error:
    st.error(
        "The uploaded file could not be read as an image."
    )

    st.exception(error)
    st.stop()


# ============================================================
# RUN PREDICTION
# ============================================================

with st.spinner("Analysing the polymer failure image..."):
    prediction_result = predict_ensemble(
        image=uploaded_image,
        loaded_models=models_ensemble,
        class_names=class_names,
        device=device,
    )


predicted_class = prediction_result[
    "predicted_class"
]

confidence = prediction_result[
    "confidence"
]

agreement_count = prediction_result[
    "agreement_count"
]

mean_probabilities = prediction_result[
    "mean_probabilities"
]

probability_std = prediction_result[
    "probability_std"
]

fold_results = prediction_result[
    "fold_results"
]


# ============================================================
# MAIN RESULT
# ============================================================

image_column, result_column = st.columns(
    [1.15, 1]
)

with image_column:
    st.subheader("Uploaded image")

    st.image(
        uploaded_image,
        caption=uploaded_file.name,
        use_container_width=True,
    )

with result_column:
    st.subheader("Prediction result")

    st.success(
        format_class_name(predicted_class)
    )

    metric_column_1, metric_column_2 = st.columns(2)

    with metric_column_1:
        st.metric(
            label="Mean confidence",
            value=f"{confidence * 100:.2f}%",
        )

    with metric_column_2:
        st.metric(
            label="Model agreement",
            value=f"{agreement_count}/5",
        )

    confidence_title, confidence_description = (
        confidence_message(
            confidence=confidence,
            agreement_count=agreement_count,
        )
    )

    if confidence_title == "High confidence":
        st.success(
            f"**{confidence_title}:** "
            f"{confidence_description}"
        )

    elif confidence_title == "Moderate confidence":
        st.warning(
            f"**{confidence_title}:** "
            f"{confidence_description}"
        )

    else:
        st.error(
            f"**{confidence_title}:** "
            f"{confidence_description}"
        )


# ============================================================
# PROBABILITY TABLE AND CHART
# ============================================================

st.divider()
st.subheader("Class probabilities")

probability_dataframe = pd.DataFrame(
    {
        "Failure class": [
            format_class_name(name)
            for name in class_names
        ],
        "Mean probability (%)": (
            mean_probabilities * 100
        ),
        "Standard deviation (%)": (
            probability_std * 100
        ),
    }
)

probability_dataframe = (
    probability_dataframe
    .sort_values(
        by="Mean probability (%)",
        ascending=False,
    )
    .reset_index(drop=True)
)

chart_column, table_column = st.columns(
    [1.3, 1]
)

with chart_column:
    chart_data = (
        probability_dataframe
        .set_index("Failure class")[
            ["Mean probability (%)"]
        ]
    )

    st.bar_chart(chart_data)

with table_column:
    display_dataframe = (
        probability_dataframe.copy()
    )

    display_dataframe[
        "Mean probability (%)"
    ] = display_dataframe[
        "Mean probability (%)"
    ].map(lambda value: f"{value:.2f}")

    display_dataframe[
        "Standard deviation (%)"
    ] = display_dataframe[
        "Standard deviation (%)"
    ].map(lambda value: f"{value:.2f}")

    st.dataframe(
        display_dataframe,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# INDIVIDUAL FOLD RESULTS
# ============================================================

with st.expander(
    "View individual fold predictions"
):
    fold_dataframe = pd.DataFrame(
        fold_results
    )

    fold_dataframe[
        "Prediction"
    ] = fold_dataframe[
        "Prediction"
    ].map(format_class_name)

    st.dataframe(
        fold_dataframe,
        use_container_width=True,
        hide_index=True,
    )


# ============================================================
# INTERPRETATION
# ============================================================

with st.expander(
    "How to interpret this result"
):
    st.write(
        """
        - **Mean confidence** is the average probability
          produced by the five models.
        - **Model agreement** shows how many models selected
          the final predicted class.
        - A result with high confidence and 4/5 or 5/5
          agreement is more consistent.
        - Low agreement or low confidence indicates that the
          image may contain ambiguous features or differ from
          the training dataset.
        """
    )

st.caption(
    "Experimental AI system for polymer failure image analysis."
)