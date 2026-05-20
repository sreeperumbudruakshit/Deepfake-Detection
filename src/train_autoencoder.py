"""
Train an Autoencoder (AGAN) on *real* image features only and evaluate
its reconstruction-error–based anomaly detection on the test set.

Usage:
    python src/train_autoencoder.py

Outputs:
    outputs/agan_autoencoder_model.h5
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping

from config import (
    RANDOM_SEED, TEST_FRACTION,
    AUTOENCODER_EPOCHS, AUTOENCODER_BATCH_SIZE,
    AUTOENCODER_VALIDATION_SPLIT, AUTOENCODER_PATIENCE,
    AUTOENCODER_LR, AUTOENCODER_MODEL_FILE,
    features_path, labels_path,
)
from utils import load_all_features

np.random.seed(RANDOM_SEED)


def build_autoencoder(input_dim: int) -> Model:
    """Simple dense autoencoder: 2048 → 128 → 64 → 128 → 2048."""
    inp = Input(shape=(input_dim,))
    x = Dense(128, activation="relu")(inp)
    x = Dense(64, activation="relu")(x)
    x = Dense(128, activation="relu")(x)
    out = Dense(input_dim, activation="linear")(x)
    model = Model(inputs=inp, outputs=out)
    model.compile(optimizer=Adam(AUTOENCODER_LR), loss="mse")
    return model


def main():
    # ── Load data ────────────────────────────────────────
    data = load_all_features(features_path, labels_path)

    required_keys = ["X_train", "y_train", "X_val", "y_val", "X_test", "y_test"]
    if not all(data[k] is not None for k in required_keys):
        print("\n🚫 Missing files. Cannot proceed.")
        return

    print("\n✅ All data loaded. Proceeding...")

    # ── Prepare training data (real samples only) ────────
    X_trainval = np.vstack([data["X_train"], data["X_val"]])
    y_trainval = np.concatenate([data["y_train"], data["y_val"]])

    real_indices = np.where(y_trainval == 1)[0]
    n_real = int(0.5 * len(real_indices))
    selected = np.random.choice(real_indices, n_real, replace=False)
    real_X_train = X_trainval[selected]
    print(f"\n🔹 Training on 50% real samples only: {real_X_train.shape}")

    # ── Prepare test subset ──────────────────────────────
    X_test = data["X_test"]
    y_test = data["y_test"]
    n_test = int(TEST_FRACTION * len(X_test))
    test_idx = np.random.choice(len(X_test), n_test, replace=False)
    X_test_small = X_test[test_idx]
    y_test_small = y_test[test_idx]
    print(f"🔸 Testing on {int(TEST_FRACTION * 100)}% of test set: {X_test_small.shape}")

    # ── Build & train ────────────────────────────────────
    autoencoder = build_autoencoder(real_X_train.shape[1])
    autoencoder.summary()

    print("\n⚙️  Training Autoencoder...")
    es = EarlyStopping(patience=AUTOENCODER_PATIENCE, restore_best_weights=True)
    autoencoder.fit(
        real_X_train, real_X_train,
        epochs=AUTOENCODER_EPOCHS,
        batch_size=AUTOENCODER_BATCH_SIZE,
        validation_split=AUTOENCODER_VALIDATION_SPLIT,
        callbacks=[es],
        verbose=1,
    )

    # ── Evaluate ─────────────────────────────────────────
    print("\n📈 Predicting reconstruction errors on test set...")
    recon = autoencoder.predict(X_test_small)
    recon_errors = np.mean((X_test_small - recon) ** 2, axis=1)

    plt.figure(figsize=(8, 4))
    plt.hist(recon_errors[y_test_small == 0], bins=50, alpha=0.7, label="Deepfake")
    plt.hist(recon_errors[y_test_small == 1], bins=50, alpha=0.7, label="Real")
    plt.title("Reconstruction Error Histogram (AGAN)")
    plt.xlabel("MSE Reconstruction Error")
    plt.ylabel("Frequency")
    plt.legend()
    plt.tight_layout()
    plt.show()

    auc = roc_auc_score(y_test_small, recon_errors)
    print(f"\n📊 AGAN ROC AUC Score: {auc:.4f}")

    # ── Save ─────────────────────────────────────────────
    autoencoder.save(AUTOENCODER_MODEL_FILE)
    print(f"\n💾 AGAN model saved as '{AUTOENCODER_MODEL_FILE}'")


if __name__ == "__main__":
    main()
