"""Unit tests for the shared static URL feature extraction pipeline."""

from __future__ import annotations

import pytest

from ml.feature_extractor import (
    FEATURE_NAMES,
    batch_extract_features,
    describe_url_signals,
    extract_url_features,
    features_to_vector,
    normalize_url,
)


def test_normalize_url_adds_scheme_and_rejects_invalid():
    assert normalize_url("example.com/login") == "http://example.com/login"
    assert normalize_url("  https://github.com/openai  ") == "https://github.com/openai"

    with pytest.raises(ValueError):
        normalize_url("")
    with pytest.raises(ValueError):
        normalize_url("ftp://example.com/file")
    with pytest.raises(ValueError):
        normalize_url("http://")


def test_extract_url_features_schema_and_values():
    url = "https://secure-login.paypal-verify.tk:8443/auth//confirm?user=alice&token=123#top"
    feats = extract_url_features(url)

    assert tuple(feats.keys()) == FEATURE_NAMES
    assert feats["is_https"] == 1.0
    assert feats["has_port"] == 1.0
    assert feats["is_suspicious_tld"] == 1.0
    assert feats["has_double_slash_in_path"] == 1.0
    assert feats["suspicious_keyword_count"] >= 3.0
    assert feats["subdomain_count"] == 1.0
    assert feats["path_depth"] == 2.0
    assert feats["url_entropy"] > 0.0

    vec = features_to_vector(feats)
    assert vec.shape == (1, len(FEATURE_NAMES))


def test_ip_and_userinfo_and_punycode_detection():
    ip_feats = extract_url_features("http://192.168.1.10/admin/login")
    assert ip_feats["has_ip_address"] == 1.0
    assert ip_feats["is_https"] == 0.0

    at_feats = extract_url_features("https://trusted.com@evil-phish.xyz/login")
    assert at_feats["has_userinfo"] == 1.0
    assert at_feats["num_at_symbols"] == 1.0
    assert at_feats["is_suspicious_tld"] == 1.0

    puny_feats = extract_url_features("https://xn--pple-43d.com/signin")
    assert puny_feats["has_punycode"] == 1.0


def test_batch_extract_features_skips_bad_rows():
    urls = [
        "https://www.wikipedia.org/wiki/Cybersecurity",
        "",
        "javascript:alert(1)",
        "http://203.0.113.5/verify?id=99",
    ]
    df, valid_idx = batch_extract_features(urls)
    assert valid_idx == [0, 3]
    assert list(df.columns) == list(FEATURE_NAMES)
    assert len(df) == 2


def test_describe_url_signals_returns_breakdown():
    info = describe_url_signals("http://198.51.100.4/login/verify")
    assert info["parsed"]["hostname"] == "198.51.100.4"
    assert len(info["feature_breakdown"]) == len(FEATURE_NAMES)
    assert any(ind["severity"] == "high" for ind in info["indicators"])
