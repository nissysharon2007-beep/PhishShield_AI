"""Model evaluation utilities for PhishShield AI."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def evaluate_classifier(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    feature_importances: np.ndarray,
) -> dict[str, Any]:
    """Compute genuine classification metrics on a held-out evaluation split."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Legitimate", "Phishing"],
        output_dict=True,
        zero_division=0,
    )

    ranked_features = sorted(
        (
            {"name": str(name), "importance": round(float(imp), 6)}
            for name, imp in zip(feature_names, feature_importances)
        ),
        key=lambda item: item["importance"],
        reverse=True,
    )

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 6),
        "precision": round(float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "recall": round(float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "f1_score": round(float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)), 6),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 6),
        "confusion_matrix": {
            "true_negative": int(tn),
            "false_positive": int(fp),
            "false_negative": int(fn),
            "true_positive": int(tp),
        },
        "per_class_report": {
            "legitimate": {
                "precision": round(float(report["Legitimate"]["precision"]), 6),
                "recall": round(float(report["Legitimate"]["recall"]), 6),
                "f1_score": round(float(report["Legitimate"]["f1-score"]), 6),
                "support": int(report["Legitimate"]["support"]),
            },
            "phishing": {
                "precision": round(float(report["Phishing"]["precision"]), 6),
                "recall": round(float(report["Phishing"]["recall"]), 6),
                "f1_score": round(float(report["Phishing"]["f1-score"]), 6),
                "support": int(report["Phishing"]["support"]),
            },
        },
        "feature_importances": ranked_features,
    }
