"""Centralized configuration for PhishShield AI."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

DATA_DIR = BASE_DIR / "data"
RAW_DATASET_PATH = DATA_DIR / "PhiUSIIL_Phishing_URL_Dataset.csv"
HF_DATASET_PATH = DATA_DIR / "urls.json"
DATASET_INFO_PATH = DATA_DIR / "dataset_info.json"

MODELS_DIR = BASE_DIR / "models"
MODEL_PATH = MODELS_DIR / "phishshield_rf_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"

# Official UCI Machine Learning Repository source for PhiUSIIL Phishing URL Dataset (ID: 967)
UCI_DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/phiusiil+phishing+url+dataset.zip"
)
# Hugging Face genuine multi-source phishing & benign full-path URL dataset
HF_DATASET_URL = (
    "https://huggingface.co/datasets/ealvaradob/phishing-dataset/resolve/main/urls.json"
)

# Class encoding used uniformly across training and inference:
#   0 = Legitimate
#   1 = Phishing
LABEL_LEGITIMATE = 0
LABEL_PHISHING = 1

RANDOM_STATE = 42
TEST_SIZE = 0.20

# Flask defaults
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 5000
