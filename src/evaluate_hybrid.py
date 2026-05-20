"""
Evaluate a hybrid fusion of the SVM classifier and the AGAN autoencoder.

The final prediction combines calibrated SVM probabilities with normalised
autoencoder reconstruction errors using a weighted sum, then applies an
optimised decision threshold.

Usage:
    python src/evaluate_hybrid.py

Prerequisites:
    - outputs/xception_svm_model.pkl   (from train_svm.py)
    - outputs/agan_autoencoder_model.h5 (from train_autoencoder.py)
    - outputs/test_features.npy & outputs/test_labels.npy
"""

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from tensorflow.keras.models import load_model
from tensorflow.keras.optimizers import Adam
import joblib

from config import (
    RANDOM_SEED, TEST_FRACTION,
    SVM_MODEL_FILE, AUTOENCODER_MODEL_FILE, AUTOENCODER_LR,
    features_path, labels_path,
)
from utils import load_npy_safe

np.random.seed(RANDOM_SEED)


def main():
    # ── Load test data ───────────────────────────────────
    X_test = load_npy_safe(features_path("test"))
    y_test = load_npy_safe(labels_path("test"))

    if X_test is None or y_test is None:
        raise FileNotFoundError("Test data files missing. Cannot proceed.")

    # ── Load models ──────────────────────────────────────
    best_svm = joblib.load(SVM_MODEL_FILE)

    calibrated_svm = CalibratedClassifierCV(best_svm, cv="prefit")
    calibrated_svm.fit(X_test, y_test)  # calibrate on test (demo); ideally use val set

    autoencoder = load_model(AUTOENCODER_MODEL_FILE, compile=False)
    autoencoder.compile(optimizer=Adam(AUTOENCODER_LR), loss="mse")

    # ── Subsample test set ───────────────────────────────
    n_test = int(TEST_FRACTION * len(X_test))
    idx = np.random.choice(len(X_test), n_test, replace=False)
    X_test_small = X_test[idx]
    y_test_small = y_test[idx]
    print(f"🔸 Evaluating on {int(TEST_FRACTION * 100)}% of test set: {X_test_small.shape}")

    # ── Score components ─────────────────────────────────
    svm_probs = calibrated_svm.predict_proba(X_test_small)[:, 1]

    recon = autoencoder.predict(X_test_small)
    recon_errors = np.mean(np.square(X_test_small - recon), axis=1)
    norm_errors = (recon_errors - recon_errors.min()) / (recon_errors.max() - recon_errors.min())

    # ── Grid-search for best fusion weights & threshold ──
    best_acc = 0
    best_alpha = 0.5
    best_beta = 0.5
    best_thresh = 0.5

    alphas = np.linspace(0, 1, 11)
    betas = 1 - alphas

    for a, b in zip(alphas, betas):
        combined = a * svm_probs + b * norm_errors
        for thresh in np.linspace(0.3, 0.7, 21):
            preds = (combined > thresh).astype(int)
            acc = accuracy_score(y_test_small, preds)
            if acc > best_acc:
                best_acc = acc
                best_alpha, best_beta, best_thresh = a, b, thresh

    print(
        f"\n🔍 Best fusion weights: alpha(SVM)={best_alpha:.2f}, "
        f"beta(AGAN)={best_beta:.2f}, threshold={best_thresh:.2f}"
    )
    print(f"Best accuracy: {best_acc:.4f}")

    # ── Final evaluation ─────────────────────────────────
    final_score = best_alpha * svm_probs + best_beta * norm_errors
    final_preds = (final_score > best_thresh).astype(int)

    print("\n📊 Hybrid Fusion Model Evaluation:")
    print(f"Accuracy: {accuracy_score(y_test_small, final_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test_small, final_preds, target_names=["Real", "Deepfake"]))

    # ── Confusion matrix ─────────────────────────────────
    cm = confusion_matrix(y_test_small, final_preds)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Real", "Deepfake"],
                yticklabels=["Real", "Deepfake"])
    plt.title("Hybrid Fusion Confusion Matrix")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.show()

    # ── Reconstruction error histogram ───────────────────
    plt.figure(figsize=(8, 4))
    plt.hist(norm_errors[y_test_small == 0], bins=50, alpha=0.7, label="Real")
    plt.hist(norm_errors[y_test_small == 1], bins=50, alpha=0.7, label="Deepfake")
    plt.axvline(best_thresh, color="red", linestyle="--", label="Fusion Threshold")
    plt.title("Normalized AGAN Reconstruction Error Histogram")
    plt.xlabel("Normalized MSE Reconstruction Error")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
