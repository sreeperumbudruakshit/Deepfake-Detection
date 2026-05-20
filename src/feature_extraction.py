"""
Extract features from the DeepFake dataset images using a pre-trained
Xception network (ImageNet weights, global average pooling).

Usage:
    python src/feature_extraction.py

Outputs (in outputs/):
    train_features.npy, train_labels.npy
    validation_features.npy, validation_labels.npy
    test_features.npy, test_labels.npy
"""

import os
import numpy as np
import cv2
from tqdm import tqdm
from tensorflow.keras.applications.xception import Xception, preprocess_input
from tensorflow.keras.models import Model

from config import (
    DATA_DIR, BATCH_SIZE, TARGET_SIZE,
    CLASS_FOLDERS, SPLITS,
    features_path, labels_path,
)


# ─── Build the feature extractor ────────────────────────
base_model = Xception(weights="imagenet", include_top=False, pooling="avg")
feature_extractor = Model(inputs=base_model.input, outputs=base_model.output)
print("Xception feature extractor loaded.")


def get_image_paths_and_labels(split: str):
    """Return lists of image file paths and integer labels for *split*."""
    image_paths = []
    labels = []
    for label, subfolder in enumerate(CLASS_FOLDERS):
        folder_path = os.path.join(DATA_DIR, split, subfolder)
        if not os.path.exists(folder_path):
            print(f"Warning: {folder_path} does not exist!")
            continue
        files = os.listdir(folder_path)
        print(f"Found {len(files)} images in {folder_path}")
        for fname in files:
            path = os.path.join(folder_path, fname)
            if os.path.isfile(path):
                image_paths.append(path)
                labels.append(label)
    return image_paths, labels


def preprocess_image(img_path: str):
    """Read, resize, and normalise a single image."""
    img = cv2.imread(img_path)
    if img is None:
        raise ValueError(f"Failed to read {img_path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img = cv2.resize(img, TARGET_SIZE)
    img = img.astype("float32") / 255.0
    return img


def extract_features_batch(image_paths: list):
    """Extract Xception features for a list of image paths."""
    features = []
    for i in tqdm(range(0, len(image_paths), BATCH_SIZE), desc="Extracting features"):
        batch_paths = image_paths[i : i + BATCH_SIZE]
        batch_imgs = []
        for p in batch_paths:
            try:
                img = preprocess_image(p)
                batch_imgs.append(img)
            except Exception as e:
                print(f"Skipping image {p} due to error: {e}")
        if not batch_imgs:
            continue
        batch_imgs = np.array(batch_imgs)
        batch_imgs = preprocess_input(batch_imgs * 255.0)
        batch_feats = feature_extractor.predict(batch_imgs, verbose=0)
        features.append(batch_feats)
    if features:
        return np.vstack(features)
    return np.array([])


def main():
    for split in SPLITS:
        print(f"\nProcessing split: {split}")
        image_paths, labels = get_image_paths_and_labels(split)
        print(f"Total images for {split}: {len(image_paths)}")

        feats = extract_features_batch(image_paths)
        labels_np = np.array(labels)

        print(f"Features shape for {split}: {feats.shape}")
        print(f"Labels shape for {split}: {labels_np.shape}")

        np.save(features_path(split), feats)
        np.save(labels_path(split), labels_np)

    print("\n✅ Feature extraction complete for all splits!")


if __name__ == "__main__":
    main()
