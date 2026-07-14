# -*- coding: utf-8 -*-
"""
Created on Wed Jul 15 06:49:54 2026

@author: zzulk
"""

from pathlib import Path

# ==================================================
# PROJECT PATHS
# ==================================================

BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "results"

# ==================================================
# DATASET
# ==================================================

NUM_CLASSES = 5

CLASS_NAMES = [
    "wear",
    "striations",
    "fibre_failure",
    "ductile_failure",
    "crazing"
]

# ==================================================
# IMAGE
# ==================================================

IMAGE_SIZE = 224

# ==================================================
# TRAINING
# ==================================================

BATCH_SIZE = 8

EPOCH_STAGE1 = 10

EPOCH_STAGE2 = 20

LEARNING_RATE_STAGE1 = 1e-3

LEARNING_RATE_STAGE2 = 1e-4

RANDOM_SEED = 42