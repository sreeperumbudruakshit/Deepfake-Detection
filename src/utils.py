"""
Shared utility functions for the DeepFake Detection project.
"""

import os
import numpy as np


def load_npy_safe(filename: str):
    """Load a .npy file if it exists, otherwise return None."""
    if os.path.exists(filename):
        print(f"✅ Loaded: {filename}")
        return np.load(filename)
    else:
        print(f"❌ File not found: {filename}")
        return None


def load_all_features(features_path_fn, labels_path_fn):
    """
    Load train / validation / test features and labels.

    Parameters
    ----------
    features_path_fn : callable  – e.g. config.features_path
    labels_path_fn   : callable  – e.g. config.labels_path

    Returns
    -------
    dict with keys 'X_train', 'y_train', 'X_val', 'y_val', 'X_test', 'y_test'
    (any value may be None if the file was not found)
    """
    data = {
        "X_train": load_npy_safe(features_path_fn("train")),
        "y_train": load_npy_safe(labels_path_fn("train")),
        "X_val": load_npy_safe(features_path_fn("validation")),
        "y_val": load_npy_safe(labels_path_fn("validation")),
        "X_test": load_npy_safe(features_path_fn("test")),
        "y_test": load_npy_safe(labels_path_fn("test")),
    }
    return data


def verify_data(data: dict):
    """Print shapes, sample values, and label counts for loaded data."""
    from collections import Counter

    for split_name in ("train", "val", "test"):
        X = data[f"X_{split_name}"]
        y = data[f"y_{split_name}"]

        if X is not None and y is not None:
            print(f"\n✅ {split_name.capitalize()} set loaded.")
            print(f"  X shape: {X.shape}")
            print(f"  y shape: {y.shape}")
            assert X.shape[0] == y.shape[0], f"❌ {split_name} features/labels count mismatch!"
            print(f"  Label counts: {Counter(y)}")
        else:
            print(f"\n🚫 {split_name.capitalize()} set not fully loaded.")
