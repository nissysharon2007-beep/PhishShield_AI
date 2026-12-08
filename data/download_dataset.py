"""Download and verify genuine labeled phishing URL datasets for PhishShield AI.

Sources:
    1. UCI Machine Learning Repository — PhiUSIIL Phishing URL Dataset (ID: 967)
       https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset
    2. Hugging Face — ealvaradob/phishing-dataset (urls.json)
       https://huggingface.co/datasets/ealvaradob/phishing-dataset

Combining both datasets ensures coverage of both legitimate root HTTPS domains
(from PhiUSIIL) and legitimate deep-path/query URLs (from ealvaradob/urls.json)
alongside diverse phishing URLs.
"""

from __future__ import annotations

import hashlib
import json
import sys
import urllib.request
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd  # noqa: E402
from config import (  # noqa: E402
    DATA_DIR,
    DATASET_INFO_PATH,
    HF_DATASET_PATH,
    HF_DATASET_URL,
    RAW_DATASET_PATH,
    UCI_DATASET_ZIP_URL,
)


def compute_sha256(file_path: Path) -> str:
    """Compute SHA-256 checksum of a file in chunks."""
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _download_file(url: str, destination: Path) -> None:
    """Download a file via HTTPS streaming."""
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "PhishShield-AI-Dataset-Fetcher/1.0"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp, destination.open("wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)


def download_and_extract_datasets(force: bool = False) -> tuple[Path, Path]:
    """Download and verify both genuine datasets into `data/`."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    zip_path = DATA_DIR / "phiusiil_phishing_url_dataset.zip"

    if RAW_DATASET_PATH.exists() and not force:
        print(f"[INFO] UCI PhiUSIIL CSV already present: {RAW_DATASET_PATH}")
    else:
        print(f"[INFO] Downloading UCI PhiUSIIL dataset from:\n       {UCI_DATASET_ZIP_URL}")
        _download_file(UCI_DATASET_ZIP_URL, zip_path)
        with zipfile.ZipFile(zip_path, "r") as zf:
            csv_members = [name for name in zf.namelist() if name.lower().endswith(".csv")]
            if not csv_members:
                raise RuntimeError("No CSV file found inside downloaded UCI archive.")
            with zf.open(csv_members[0]) as src, RAW_DATASET_PATH.open("wb") as dst:
                while True:
                    chunk = src.read(1024 * 256)
                    if not chunk:
                        break
                    dst.write(chunk)
        zip_path.unlink(missing_ok=True)
        print(f"[INFO] Extracted UCI CSV to: {RAW_DATASET_PATH}")

    if HF_DATASET_PATH.exists() and not force:
        print(f"[INFO] Hugging Face urls.json already present: {HF_DATASET_PATH}")
    else:
        print(f"[INFO] Downloading Hugging Face urls.json from:\n       {HF_DATASET_URL}")
        _download_file(HF_DATASET_URL, HF_DATASET_PATH)
        print(f"[INFO] Saved Hugging Face dataset to: {HF_DATASET_PATH}")

    inspect_and_record_metadata(RAW_DATASET_PATH, HF_DATASET_PATH)
    return RAW_DATASET_PATH, HF_DATASET_PATH


def inspect_and_record_metadata(uci_csv_path: Path, hf_json_path: Path) -> dict:
    """Inspect both genuine datasets and save combined provenance metadata JSON."""
    uci_df = pd.read_csv(uci_csv_path, usecols=["URL", "label"], encoding="utf-8", low_memory=False)
    uci_counts = {str(k): int(v) for k, v in uci_df["label"].value_counts(dropna=False).items()}

    hf_df = pd.read_json(hf_json_path)
    hf_counts = {str(k): int(v) for k, v in hf_df["label"].value_counts(dropna=False).items()}

    metadata = {
        "dataset_name": "UCI PhiUSIIL + HuggingFace Phishing URL Corpus",
        "source": "UCI ML Repository (ID: 967) & HuggingFace (ealvaradob/phishing-dataset)",
        "sha256": compute_sha256(uci_csv_path),
        "sources": [
            {
                "name": "PhiUSIIL Phishing URL Dataset",
                "source": "UCI Machine Learning Repository (Dataset ID: 967)",
                "source_url": "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset",
                "filename": uci_csv_path.name,
                "sha256": compute_sha256(uci_csv_path),
                "total_rows": int(len(uci_df)),
                "raw_label_counts": uci_counts,
                "label_convention": "1 = Legitimate, 0 = Phishing",
            },
            {
                "name": "ealvaradob/phishing-dataset (urls.json)",
                "source": "Hugging Face Datasets",
                "source_url": "https://huggingface.co/datasets/ealvaradob/phishing-dataset",
                "filename": hf_json_path.name,
                "sha256": compute_sha256(hf_json_path),
                "total_rows": int(len(hf_df)),
                "raw_label_counts": hf_counts,
                "label_convention": "0 = Legitimate, 1 = Phishing",
            },
        ],
    }

    DATASET_INFO_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print("[INFO] Dataset inspection summary saved to:", DATASET_INFO_PATH)
    print(f"       UCI PhiUSIIL rows       : {len(uci_df):,} {uci_counts}")
    print(f"       HuggingFace urls.json   : {len(hf_df):,} {hf_counts}")
    return metadata


if __name__ == "__main__":
    download_and_extract_datasets()
