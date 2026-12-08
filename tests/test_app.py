"""Integration tests for the PhishShield AI Flask application and API."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

from app import create_app
from ml.feature_extractor import FEATURE_NAMES, batch_extract_features


def _build_test_artifacts(tmp_path: Path) -> tuple[Path, Path]:
    """Train a tiny deterministic RandomForest using the shared feature pipeline."""
    urls = [
        "https://www.wikipedia.org/wiki/Python",
        "https://docs.python.org/3/library/index.html",
        "https://github.com/scikit-learn/scikit-learn",
        "https://www.ietf.org/rfc/rfc2616.txt",
        "http://192.168.1.10/paypal-verify.tk/login?token=12345",
        "http://secure-login.amazon-update.xyz/auth//confirm?id=99",
        "http://203.0.113.5/signin/password/reset",
        "http://xn--pple-43d.com@evil.ml/verify",
    ]
    labels = np.array([0, 0, 0, 0, 1, 1, 1, 1], dtype=int)

    x_df, valid_idx = batch_extract_features(urls)
    assert len(valid_idx) == len(urls)

    clf = RandomForestClassifier(n_estimators=20, random_state=42)
    clf.fit(x_df.to_numpy(dtype=np.float64), labels)

    model_path = tmp_path / "test_rf.joblib"
    joblib.dump(
        {
            "model": clf,
            "feature_names": list(FEATURE_NAMES),
            "label_mapping": {0: "Legitimate", 1: "Phishing"},
            "model_type": "RandomForestClassifier",
        },
        model_path,
    )

    metrics_path = tmp_path / "test_metrics.json"
    metrics_path.write_text(
        json.dumps(
            {
                "model_name": "Random Forest Classifier",
                "dataset": {
                    "name": "Test Dataset",
                    "source": "Unit Test",
                    "total_valid_samples": 8,
                    "train_samples": 6,
                    "test_samples": 2,
                    "class_distribution": {"legitimate": 4, "phishing": 4},
                },
                "hyperparameters": {"n_estimators": 20},
                "metrics": {
                    "accuracy": 1.0,
                    "precision": 1.0,
                    "recall": 1.0,
                    "f1_score": 1.0,
                    "roc_auc": 1.0,
                    "confusion_matrix": {
                        "true_negative": 1,
                        "false_positive": 0,
                        "false_negative": 0,
                        "true_positive": 1,
                    },
                    "per_class_report": {
                        "legitimate": {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "support": 1},
                        "phishing": {"precision": 1.0, "recall": 1.0, "f1_score": 1.0, "support": 1},
                    },
                    "feature_importances": [{"name": "url_length", "importance": 0.5}],
                },
                "trained_at": "2026-01-01T00:00:00Z",
                "training_duration_seconds": 0.1,
            }
        ),
        encoding="utf-8",
    )
    return model_path, metrics_path


def test_health_and_dashboard_routes(tmp_path: Path):
    model_path, metrics_path = _build_test_artifacts(tmp_path)
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    client = app.test_client()

    res_page = client.get("/")
    assert res_page.status_code == 200
    assert b"PhishShield" in res_page.data

    res_health = client.get("/api/health")
    assert res_health.status_code == 200
    health = res_health.get_json()
    assert health["model_loaded"] is True
    assert health["feature_count"] == len(FEATURE_NAMES)

    res_features = client.get("/api/features")
    assert res_features.status_code == 200
    assert res_features.get_json()["count"] == len(FEATURE_NAMES)

    res_metrics = client.get("/api/metrics")
    assert res_metrics.status_code == 200
    assert res_metrics.get_json()["metrics"]["metrics"]["accuracy"] == 1.0


def test_predict_and_validation(tmp_path: Path):
    model_path, metrics_path = _build_test_artifacts(tmp_path)
    app = create_app(model_path=model_path, metrics_path=metrics_path)
    client = app.test_client()

    bad = client.post("/api/predict", json={"url": ""})
    assert bad.status_code == 400

    bad_scheme = client.post("/api/predict", json={"url": "javascript:alert(1)"})
    assert bad_scheme.status_code == 400

    res = client.post(
        "/api/predict",
        json={"url": "http://192.168.1.50/paypal-verify.tk/login?token=999"},
    )
    assert res.status_code == 200
    body = res.get_json()
    assert body["prediction"] in {"Phishing", "Legitimate"}
    assert 0.0 <= body["phishing_probability"] <= 100.0
    assert len(body["feature_breakdown"]) == len(FEATURE_NAMES)

    batch = client.post(
        "/api/batch-predict",
        json={"urls": ["https://www.wikipedia.org/", "http://192.168.1.50/login"]},
    )
    assert batch.status_code == 200
    assert batch.get_json()["count"] == 2
