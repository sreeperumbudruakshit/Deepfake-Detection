"""
Download and prepare the DeepFake database from Kaggle.

Usage:
    1. Copy .env.example → .env and fill in your Kaggle credentials.
    2. Run:  python src/data_setup.py

The dataset will be downloaded and extracted into  data/deepfake_database/
"""

import os
import zipfile
from dotenv import load_dotenv

# ─── Load environment variables ─────────────────────────
load_dotenv()

KAGGLE_USERNAME = os.getenv("KAGGLE_USERNAME")
KAGGLE_KEY = os.getenv("KAGGLE_KEY")

if not KAGGLE_USERNAME or not KAGGLE_KEY:
    raise EnvironmentError(
        "Kaggle credentials not found. "
        "Please create a .env file from .env.example and fill in KAGGLE_USERNAME and KAGGLE_KEY."
    )

# Kaggle API reads credentials from env vars with these exact names
os.environ["KAGGLE_USERNAME"] = KAGGLE_USERNAME
os.environ["KAGGLE_KEY"] = KAGGLE_KEY

from kaggle.api.kaggle_api_extended import KaggleApi  # noqa: E402

# ─── Configuration ───────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
DATASET_SLUG = "iamshahzaibkhan/deepfake-database"
ZIP_FILENAME = "deepfake-database.zip"


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("🔑 Authenticating with Kaggle API...")
    api = KaggleApi()
    api.authenticate()

    zip_path = os.path.join(DATA_DIR, ZIP_FILENAME)

    print(f"⬇️  Downloading dataset: {DATASET_SLUG} ...")
    api.dataset_download_files(DATASET_SLUG, path=DATA_DIR, unzip=False)

    print("📦 Extracting dataset...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_DIR)

    # Clean up zip
    if os.path.exists(zip_path):
        os.remove(zip_path)
        print("🗑️  Removed zip file.")

    print(f"✅ Dataset ready at: {DATA_DIR}")


if __name__ == "__main__":
    main()
