"""Train and evaluate the PhishShield AI Random Forest phishing detector.

Pipeline guarantees:
    1. Loads genuine labeled URLs from BOTH:
       - UCI PhiUSIIL Phishing URL Dataset (`data/PhiUSIIL_Phishing_URL_Dataset.csv`)
       - Hugging Face `ealvaradob/phishing-dataset` (`data/urls.json`)
       Combining both prevents root-only legitimate URL bias and provides
       authentic coverage of HTTPS root domains, deep-path legitimate URLs,
       and diverse phishing URLs.
    2. Standardizes labels to canonical PhishShield encoding:
       0 = Legitimate, 1 = Phishing.
    3. Deduplicates URLs before stratified train/test splitting to prevent leakage.
    4. Extracts all 32 static features using `ml.feature_extractor.batch_extract_features`,
       the exact same module invoked by the Flask API during live inference.
    5. Trains a scikit-learn `RandomForestClassifier` and saves genuine held-out
       test metrics (`accuracy`, `precision`, `recall`, `f1_score`, `roc_auc`,
       confusion matrix, and feature importances) to `models/model_metrics.json`.
"""

from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402

from config import (  # noqa: E402
    HF_DATASET_PATH,
    LABEL_LEGITIMATE,
    LABEL_PHISHING,
    METRICS_PATH,
    MODEL_PATH,
    MODELS_DIR,
    RANDOM_STATE,
    RAW_DATASET_PATH,
    TEST_SIZE,
)
from ml.evaluator import evaluate_classifier  # noqa: E402
from ml.feature_extractor import FEATURE_NAMES, batch_extract_features  # noqa: E402


def load_and_prepare_dataset(
    uci_csv_path: Path = RAW_DATASET_PATH,
    hf_json_path: Path = HF_DATASET_PATH,
) -> tuple[pd.DataFrame, np.ndarray, dict[str, int]]:
    """Load genuine datasets, harmonize labels, deduplicate, and extract features."""
    if not uci_csv_path.exists() or not hf_json_path.exists():
        raise FileNotFoundError(
            "Required dataset files missing. Run `python data/download_dataset.py` first."
        )

    print(f"[INFO] Loading UCI PhiUSIIL from {uci_csv_path} ...", flush=True)
    uci_df = pd.read_csv(uci_csv_path, usecols=["URL", "label"], encoding="utf-8", low_memory=False)
    uci_df = uci_df.rename(columns={"URL": "url"})
    # PhiUSIIL raw convention: 1 = Legitimate, 0 = Phishing -> map to canonical 0 / 1
    uci_df["label"] = np.where(uci_df["label"].astype(int) == 0, LABEL_PHISHING, LABEL_LEGITIMATE)

    print(f"[INFO] Loading Hugging Face urls.json from {hf_json_path} ...", flush=True)
    hf_df = pd.read_json(hf_json_path).rename(columns={"text": "url"})
    hf_df = hf_df.dropna(subset=["url", "label"]).copy()
    hf_df["url"] = hf_df["url"].astype(str).str.strip()
    hf_df["label"] = hf_df["label"].astype(int)

    # Stratified subset from Hugging Face urls.json to keep class and scheme balance:
    # include all HTTPS legitimate deep-path URLs + 60k other legitimate + 90k phishing
    hf_legit_https = hf_df[(hf_df["label"] == LABEL_LEGITIMATE) & (hf_df["url"].str.startswith("https://"))]
    hf_legit_other = hf_df[
        (hf_df["label"] == LABEL_LEGITIMATE) & (~hf_df["url"].str.startswith("https://"))
    ].sample(n=60000, random_state=RANDOM_STATE)
    hf_phish = hf_df[hf_df["label"] == LABEL_PHISHING].sample(n=90000, random_state=RANDOM_STATE)

    combined = pd.concat([uci_df, hf_legit_https, hf_legit_other, hf_phish], ignore_index=True)
    raw_rows = len(combined)

    combined = combined.dropna(subset=["url", "label"]).copy()
    combined["url"] = combined["url"].astype(str).str.strip()
    combined = combined[combined["url"] != ""]
    combined = combined.drop_duplicates(subset=["url"], keep="first").reset_index(drop=True)
    dedup_rows = len(combined)

    canonical_labels = combined["label"].astype(int).to_numpy()
    if not set(np.unique(canonical_labels)).issubset({LABEL_LEGITIMATE, LABEL_PHISHING}):
        raise ValueError(f"Unexpected canonical label values: {np.unique(canonical_labels)}")

    print(f"[INFO] Extracting {len(FEATURE_NAMES)} static features for {dedup_rows:,} unique URLs ...", flush=True)
    t_feat = time.perf_counter()
    feature_df, valid_indices = batch_extract_features(combined["url"].tolist(), progress_every=100000)
    print(f"[INFO] Extracted features for {len(valid_indices):,} URLs in {time.perf_counter() - t_feat:.2f}s", flush=True)
    y = canonical_labels[valid_indices]

    stats = {
        "raw_rows": int(raw_rows),
        "deduplicated_rows": int(dedup_rows),
        "valid_extracted_rows": int(len(y)),
        "skipped_invalid_urls": int(dedup_rows - len(y)),
        "legitimate_count": int(np.sum(y == LABEL_LEGITIMATE)),
        "phishing_count": int(np.sum(y == LABEL_PHISHING)),
    }
    return feature_df, y, stats


def train_and_evaluate() -> dict:
    """Run full training and evaluation workflow and persist model + metrics."""
    started = time.perf_counter()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    X_df, y, ds_stats = load_and_prepare_dataset()
    X = X_df.to_numpy(dtype=np.float64)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    hyperparams = {
        "n_estimators": 100,
        "max_depth": 22,
        "min_samples_split": 4,
        "min_samples_leaf": 2,
        "class_weight": "balanced_subsample",
        "random_state": RANDOM_STATE,
    }

    print(
        f"[INFO] Training RandomForestClassifier on {len(X_train):,} samples "
        f"(testing on {len(X_test):,}) ...",
        flush=True,
    )
    clf = RandomForestClassifier(**hyperparams)
    with joblib.parallel_backend("threading", n_jobs=4):
        clf.fit(X_train, y_train)
    print(f"[INFO] Model fit complete in {time.perf_counter() - started:.2f}s total", flush=True)

    y_pred = clf.predict(X_test)
    phish_col_idx = list(clf.classes_).index(LABEL_PHISHING)
    y_prob = clf.predict_proba(X_test)[:, phish_col_idx]

    eval_metrics = evaluate_classifier(
        y_true=y_test,
        y_pred=y_pred,
        y_prob=y_prob,
        feature_names=FEATURE_NAMES,
        feature_importances=clf.feature_importances_,
    )

    duration_sec = round(time.perf_counter() - started, 2)
    trained_at = datetime.now(timezone.utc).isoformat()

    model_bundle = {
        "model": clf,
        "feature_names": list(FEATURE_NAMES),
        "label_mapping": {LABEL_LEGITIMATE: "Legitimate", LABEL_PHISHING: "Phishing"},
        "model_type": "RandomForestClassifier",
        "trained_at": trained_at,
        "training_samples": int(len(X_train)),
        "test_samples": int(len(X_test)),
    }
    joblib.dump(model_bundle, MODEL_PATH, compress=3)

    metrics_payload = {
        "model_name": "Random Forest Classifier",
        "dataset": {
            "name": "UCI PhiUSIIL + HuggingFace Phishing Corpus",
            "source": "UCI ML Repository (ID: 967) & HuggingFace (ealvaradob/phishing-dataset)",
            "raw_rows": ds_stats["raw_rows"],
            "total_valid_samples": ds_stats["valid_extracted_rows"],
            "skipped_invalid_urls": ds_stats["skipped_invalid_urls"],
            "train_samples": int(len(X_train)),
            "test_samples": int(len(X_test)),
            "class_distribution": {
                "legitimate": ds_stats["legitimate_count"],
                "phishing": ds_stats["phishing_count"],
            },
            "test_split_ratio": TEST_SIZE,
            "random_state": RANDOM_STATE,
        },
        "hyperparameters": hyperparams,
        "metrics": eval_metrics,
        "trained_at": trained_at,
        "training_duration_seconds": duration_sec,
    }
    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    print("\n[RESULT] Held-Out Test Set Evaluation (Genuine Multi-Source Corpus):")
    print(f"         Accuracy  : {eval_metrics['accuracy'] * 100:.2f}%")
    print(f"         Precision : {eval_metrics['precision'] * 100:.2f}%")
    print(f"         Recall    : {eval_metrics['recall'] * 100:.2f}%")
    print(f"         F1-Score  : {eval_metrics['f1_score'] * 100:.2f}%")
    print(f"         ROC-AUC   : {eval_metrics['roc_auc'] * 100:.2f}%")
    print(f"         Confusion : {eval_metrics['confusion_matrix']}")
    print(f"         Saved model   -> {MODEL_PATH}")
    print(f"         Saved metrics -> {METRICS_PATH}")
    print(f"         Completed in {duration_sec}s")
    return metrics_payload


if __name__ == "__main__":
    train_and_evaluate()
