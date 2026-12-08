# PhishShield AI — AI-Based Phishing Website Detection System

PhishShield AI is a B.Tech cybersecurity and machine learning web application that classifies URLs as **Legitimate** or **Phishing** using a **Random Forest** classifier trained on a combined multi-source genuine labeled corpus (**UCI PhiUSIIL Phishing URL Dataset** + **Hugging Face `ealvaradob/phishing-dataset`**).

## Key Guarantees

- **Zero-Visit Safe Static Analysis**: Every URL is inspected purely via lexical and structural parsing (`urllib.parse`, `ipaddress`, regular expressions, and Shannon entropy). The system **never** issues outbound DNS queries, HTTP requests, or headless browser visits to suspicious websites.
- **Unified Training & Live Inference Pipeline**: Both offline training (`ml/train_model.py`) and live Flask API classification (`app.py`) call the exact same 32-feature extraction module (`ml/feature_extractor.py`), preventing training-serving skew.
- **Genuine Evaluation Metrics**: All accuracy, precision, recall, F1-score, ROC-AUC, confusion matrix counts, and feature importances are computed directly on a stratified 20% held-out test split and persisted in `models/model_metrics.json`.

---

## Project Structure

```text
phishshield-ai/
├── app.py                          # Flask server, HTML route, and REST API endpoints
├── config.py                       # Centralized paths, label constants, and server settings
├── requirements.txt                # Pinned Python dependencies
├── README.md                       # Project documentation and run instructions
├── data/
│   ├── download_dataset.py         # Downloads & verifies genuine UCI PhiUSIIL dataset (ID 967)
│   └── dataset_info.json           # Generated dataset metadata, SHA-256, and label counts
├── ml/
│   ├── __init__.py
│   ├── feature_extractor.py        # Shared 32-feature static URL extractor & signal analyzer
│   ├── evaluator.py                # Accuracy, Precision, Recall, F1, ROC-AUC, Confusion Matrix
│   └── train_model.py              # End-to-end training & held-out evaluation pipeline
├── models/
│   ├── phishshield_rf_model.joblib # Serialized Random Forest model + feature schema bundle
│   └── model_metrics.json          # Genuine test evaluation metrics and feature importances
├── static/
│   ├── css/style.css               # Dark-theme SOC dashboard styling
│   └── js/app.js                   # Interactive scanner, batch scan, metrics & history logic
├── templates/
│   └── index.html                  # Cybersecurity SOC dashboard UI
└── tests/
    ├── __init__.py
    ├── test_feature_extractor.py   # Unit tests for URL validation and feature extraction
    └── test_app.py                 # Flask API and inference integration tests
```

---

## Setup & How to Run

### 1. Create and Activate Virtual Environment
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

### 2. Install Dependencies
```powershell
pip install -r requirements.txt
```

### 3. Download the Genuine Datasets
```powershell
python data/download_dataset.py
```
This downloads both genuine sources into `data/` and writes `data/dataset_info.json` with SHA-256 checksums and label counts:
- **UCI PhiUSIIL Phishing URL Dataset (ID: 967)** (`PhiUSIIL_Phishing_URL_Dataset.csv`, raw `1 = Legitimate`, `0 = Phishing`)
- **Hugging Face `ealvaradob/phishing-dataset`** (`urls.json`, raw `0 = Legitimate`, `1 = Phishing`)

Combining both prevents root-only legitimate URL bias (since PhiUSIIL's legitimate class contains homepage URLs while `urls.json` contributes legitimate deep-path and query URLs).

### 4. Train & Evaluate the Random Forest Model
```powershell
python -m ml.train_model
```
This deduplicates URLs, extracts all 32 features via `ml/feature_extractor.py`, performs a stratified 80/20 split, trains `RandomForestClassifier`, and writes:
- `models/phishshield_rf_model.joblib`
- `models/model_metrics.json`

### 5. Run the Flask Web Application
```powershell
python app.py
```
Open **http://127.0.0.1:5000** in your browser.

### 6. Run Automated Tests
```powershell
pytest -v
```

---

## REST API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Renders the PhishShield AI cybersecurity dashboard |
| `GET` | `/api/health` | Returns backend & model readiness status |
| `GET` | `/api/features` | Lists all 32 static URL features and descriptions |
| `GET` | `/api/metrics` | Returns genuine evaluation metrics and dataset provenance |
| `POST` | `/api/predict` | Classifies a single `{"url": "..."}` safely |
| `POST` | `/api/batch-predict` | Classifies up to 25 URLs in `{"urls": [...]}` |
