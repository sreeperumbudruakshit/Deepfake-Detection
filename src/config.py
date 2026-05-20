"""
Configuration constants for the DeepFake Detection project.
"""

import os

# ─── Paths ───────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data", "deepfake_database")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

# Ensure output directory exists
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─── Feature Extraction ─────────────────────────────────
BATCH_SIZE = 32
TARGET_SIZE = (256, 256)

# Class sub-folders inside each split (train / validation / test)
CLASS_FOLDERS = ["df", "real"]     # label 0 = deepfake, label 1 = real
SPLITS = ["train", "validation", "test"]

# ─── SVM Training ───────────────────────────────────────
RANDOM_SEED = 42
TRAIN_FRACTION = 0.5   # fraction of train+val data used for SVM fitting
TEST_FRACTION = 0.5    # fraction of test data used for SVM evaluation

SVM_PARAM_GRID = {
    "C": [0.1, 1, 10],
    "kernel": ["rbf", "linear"],
    "gamma": ["scale", "auto"],
}

# ─── Autoencoder (AGAN) Training ────────────────────────
AUTOENCODER_EPOCHS = 77
AUTOENCODER_BATCH_SIZE = 64
AUTOENCODER_VALIDATION_SPLIT = 0.2
AUTOENCODER_PATIENCE = 5            # EarlyStopping patience
AUTOENCODER_LR = 1e-3

# ─── Output file names ──────────────────────────────────
SVM_MODEL_FILE = os.path.join(OUTPUT_DIR, "xception_svm_model.pkl")
AUTOENCODER_MODEL_FILE = os.path.join(OUTPUT_DIR, "agan_autoencoder_model.h5")


def features_path(split: str) -> str:
    """Return path for a split's feature .npy file."""
    return os.path.join(OUTPUT_DIR, f"{split}_features.npy")


def labels_path(split: str) -> str:
    """Return path for a split's label .npy file."""
    return os.path.join(OUTPUT_DIR, f"{split}_labels.npy")
