"""
Train an SVM classifier on the extracted Xception features using
GridSearchCV for hyperparameter tuning.

Usage:
    python src/train_svm.py

Outputs:
    outputs/xception_svm_model.pkl
"""

import numpy as np
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import seaborn as sns
import matplotlib.pyplot as plt
import joblib

from config import (
    RANDOM_SEED, TRAIN_FRACTION, TEST_FRACTION,
    SVM_PARAM_GRID, SVM_MODEL_FILE,
    features_path, labels_path,
)
from utils import load_all_features, verify_data

np.random.seed(RANDOM_SEED)


def main():
    # ── Load data ────────────────────────────────────────
    data = load_all_features(features_path, labels_path)
    verify_data(data)

    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    required = [X_train, y_train, X_val, y_val, X_test, y_test]
    if not all(x is not None for x in required):
        print("\n🚫 One or more required files are missing. Training aborted.")
        return

    print("\n✅ All feature and label files loaded successfully.")

    # ── Combine train + validation, then sample ─────────
    X_trainval = np.vstack([X_train, X_val])
    y_trainval = np.concatenate([y_train, y_val])

    X_trainval_sampled, _, y_trainval_sampled, _ = train_test_split(
        X_trainval, y_trainval,
        train_size=TRAIN_FRACTION,
        stratify=y_trainval,
        random_state=RANDOM_SEED,
    )
    print(f"\n🔄 Using {int(TRAIN_FRACTION * 100)}% of Train+Validation: {X_trainval_sampled.shape}")

    X_test_small, _, y_test_small, _ = train_test_split(
        X_test, y_test,
        train_size=TEST_FRACTION,
        stratify=y_test,
        random_state=RANDOM_SEED,
    )
    print(f"🔄 Using {int(TEST_FRACTION * 100)}% of Test Set: {X_test_small.shape}")

    # ── Grid search ──────────────────────────────────────
    print("\n🔍 Tuning SVM hyperparameters using GridSearchCV...")
    svm = SVC(probability=True, max_iter=-1)
    grid = GridSearchCV(svm, SVM_PARAM_GRID, cv=3, scoring="accuracy", verbose=2, n_jobs=-1)
    grid.fit(X_trainval_sampled, y_trainval_sampled)

    print("\n✅ Best SVM parameters:")
    print(grid.best_params_)
    best_svm = grid.best_estimator_

    # ── Evaluation ───────────────────────────────────────
    print("\n📊 Validation Set Evaluation")
    val_preds = best_svm.predict(X_val)
    print(f"Validation Accuracy: {accuracy_score(y_val, val_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_val, val_preds, target_names=["Deepfake", "Real"]))

    print("\n📊 Test Set Evaluation")
    test_preds = best_svm.predict(X_test_small)
    print(f"Test Accuracy: {accuracy_score(y_test_small, test_preds):.4f}")
    print("Classification Report:")
    print(classification_report(y_test_small, test_preds, target_names=["Deepfake", "Real"]))

    cm = confusion_matrix(y_test_small, test_preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                xticklabels=["Deepfake", "Real"],
                yticklabels=["Deepfake", "Real"])
    plt.title("Test Set Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.show()

    # ── Save ─────────────────────────────────────────────
    joblib.dump(best_svm, SVM_MODEL_FILE)
    print(f"\n💾 Trained SVM model saved as '{SVM_MODEL_FILE}'")


if __name__ == "__main__":
    main()
