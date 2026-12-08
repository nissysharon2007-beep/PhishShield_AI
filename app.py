"""PhishShield AI - Flask Web Application & REST API."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import joblib
from flask import Flask, jsonify, render_template, request

from config import DATASET_INFO_PATH, DEFAULT_HOST, DEFAULT_PORT, METRICS_PATH, MODEL_PATH
from ml.feature_extractor import FEATURE_NAMES, FEATURE_SPECS, describe_url_signals, features_to_vector

logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(levelname)s: %(message)s")
logger = logging.getLogger("phishshield")


def _classify_risk_level(phishing_probability: float) -> str:
    """Map genuine model phishing probability (0..1) to a SOC severity tier."""
    if phishing_probability >= 0.80:
        return "Critical"
    if phishing_probability >= 0.50:
        return "High"
    if phishing_probability >= 0.25:
        return "Moderate"
    return "Low"


def load_model_bundle(model_path: Path = MODEL_PATH) -> dict[str, Any] | None:
    """Load trained Random Forest artifact bundle from disk if available."""
    if not model_path.exists():
        logger.warning("Trained model artifact not found at %s", model_path)
        return None
    bundle = joblib.load(model_path)
    expected = list(FEATURE_NAMES)
    if list(bundle.get("feature_names", [])) != expected:
        raise RuntimeError(
            "Loaded model feature schema does not match ml.feature_extractor.FEATURE_NAMES. "
            "Retrain the model using `python -m ml.train_model`."
        )
    return bundle


def load_json_file(path: Path) -> dict[str, Any] | None:
    """Load a JSON file if it exists."""
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def create_app(model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> Flask:
    """Application factory for PhishShield AI."""
    app = Flask(__name__)
    app.config["MODEL_BUNDLE"] = load_model_bundle(model_path)
    app.config["METRICS_PATH"] = metrics_path
    app.config["MODEL_PATH"] = model_path

    def _get_bundle() -> dict[str, Any] | None:
        if app.config["MODEL_BUNDLE"] is None:
            app.config["MODEL_BUNDLE"] = load_model_bundle(app.config["MODEL_PATH"])
        return app.config["MODEL_BUNDLE"]

    def _predict_single(raw_url: str, bundle: dict[str, Any]) -> dict[str, Any]:
        signals = describe_url_signals(raw_url)
        vector = features_to_vector(signals["features"])

        model = bundle["model"]
        probs = model.predict_proba(vector)[0]
        # Class index order from sklearn model.classes_ (expected [0, 1])
        classes = list(model.classes_)
        legit_idx = classes.index(0)
        phish_idx = classes.index(1)

        legit_prob = float(probs[legit_idx])
        phish_prob = float(probs[phish_idx])
        pred_label_id = int(model.predict(vector)[0])
        verdict = "Phishing" if pred_label_id == 1 else "Legitimate"

        return {
            "input_url": raw_url,
            "normalized_url": signals["normalized_url"],
            "prediction": verdict,
            "label_id": pred_label_id,
            "phishing_probability": round(phish_prob * 100, 2),
            "legitimate_probability": round(legit_prob * 100, 2),
            "confidence": round(max(phish_prob, legit_prob) * 100, 2),
            "risk_level": _classify_risk_level(phish_prob),
            "parsed": signals["parsed"],
            "indicators": signals["indicators"],
            "features": signals["features"],
            "feature_breakdown": signals["feature_breakdown"],
        }

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/health")
    def health():
        bundle = _get_bundle()
        return jsonify({
            "status": "ok",
            "model_loaded": bundle is not None,
            "feature_count": len(FEATURE_NAMES),
            "model_type": bundle.get("model_type") if bundle else None,
        })

    @app.get("/api/features")
    def feature_specs():
        return jsonify({
            "count": len(FEATURE_SPECS),
            "features": [
                {
                    "name": spec.name,
                    "label": spec.label,
                    "category": spec.category,
                    "description": spec.description,
                }
                for spec in FEATURE_SPECS
            ],
        })

    @app.get("/api/metrics")
    def metrics():
        metrics_data = load_json_file(app.config["METRICS_PATH"])
        if metrics_data is None:
            return jsonify({
                "error": "Model metrics not found. Run `python -m ml.train_model` first."
            }), 503

        dataset_info = load_json_file(DATASET_INFO_PATH)
        return jsonify({
            "metrics": metrics_data,
            "dataset_info": dataset_info,
        })

    @app.post("/api/predict")
    def predict():
        bundle = _get_bundle()
        if bundle is None:
            return jsonify({
                "error": "Trained model is not loaded. Run `python -m ml.train_model` first."
            }), 503

        payload = request.get_json(silent=True) or {}
        raw_url = payload.get("url", "")
        if not isinstance(raw_url, str) or not raw_url.strip():
            return jsonify({"error": "Please provide a non-empty 'url' string."}), 400
        if len(raw_url) > 2048:
            return jsonify({"error": "URL exceeds maximum allowed length of 2048 characters."}), 400

        try:
            result = _predict_single(raw_url, bundle)
        except ValueError as exc:
            return jsonify({"error": str(exc)}), 400

        return jsonify(result)

    @app.post("/api/batch-predict")
    def batch_predict():
        bundle = _get_bundle()
        if bundle is None:
            return jsonify({
                "error": "Trained model is not loaded. Run `python -m ml.train_model` first."
            }), 503

        payload = request.get_json(silent=True) or {}
        urls = payload.get("urls", [])
        if not isinstance(urls, list) or not urls:
            return jsonify({"error": "Provide a non-empty 'urls' list."}), 400
        if len(urls) > 25:
            return jsonify({"error": "Batch size is limited to 25 URLs per request."}), 400

        results = []
        for item in urls:
            if not isinstance(item, str):
                results.append({"input_url": str(item), "error": "URL must be a string."})
                continue
            try:
                res = _predict_single(item, bundle)
                results.append({
                    "input_url": res["input_url"],
                    "normalized_url": res["normalized_url"],
                    "prediction": res["prediction"],
                    "phishing_probability": res["phishing_probability"],
                    "confidence": res["confidence"],
                    "risk_level": res["risk_level"],
                })
            except ValueError as exc:
                results.append({"input_url": item, "error": str(exc)})

        return jsonify({"count": len(results), "results": results})

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host=DEFAULT_HOST, port=DEFAULT_PORT, debug=False)
