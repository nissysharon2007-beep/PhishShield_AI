"""Safe, deterministic static URL feature extraction pipeline for PhishShield AI.

Both model training and live URL classification MUST use this module so that
features, preprocessing, and column ordering are 100% identical.

Security guarantee:
    This module performs purely static lexical and structural analysis of URL
    strings using Python's standard library (`urllib.parse`, `ipaddress`, `re`,
    `math`). It NEVER performs DNS lookups, HTTP requests, redirects, or any
    form of active network contact with suspicious websites.
"""

from __future__ import annotations

import ipaddress
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

import numpy as np
import pandas as pd

SUSPICIOUS_TLDS = frozenset({
    "tk", "ml", "ga", "cf", "gq", "xyz", "top", "work", "click", "link",
    "zip", "mov", "icu", "cam", "rest", "buzz", "info", "club", "online",
    "site", "live", "loan", "win", "bid", "vip", "cc", "pw", "quest", "surf",
})

URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "is.gd", "buff.ly",
    "rb.gy", "shorturl.at", "cutt.ly", "rebrand.ly", "tiny.cc", "soo.gd",
    "clck.ru", "v.gd", "short.io",
})

SUSPICIOUS_KEYWORDS = (
    "login", "signin", "sign-in", "verify", "secure", "security", "account",
    "update", "confirm", "banking", "wallet", "password", "credential",
    "suspend", "unlock", "billing", "invoice", "paypal", "appleid",
    "microsoft", "amazon", "webscr", "token", "auth", "recover", "support",
)

_HEX_OR_INT_IP_RE = re.compile(r"^(0x[0-9a-f]+|\d+)$", re.IGNORECASE)
_TOKEN_SPLIT_RE = re.compile(r"[^a-z0-9]+")
_WHITESPACE_OR_NULL_RE = re.compile(r"[\s\x00]")
_NON_ALNUM_RE = re.compile(r"[\W_]+", re.UNICODE)


@dataclass(frozen=True)
class FeatureSpec:
    """Metadata describing an extracted URL feature."""

    name: str
    label: str
    category: str
    description: str


FEATURE_SPECS: tuple[FeatureSpec, ...] = (
    FeatureSpec("url_length", "URL Length", "Length", "Total number of characters in the normalized URL."),
    FeatureSpec("hostname_length", "Hostname Length", "Length", "Character length of the domain/host portion."),
    FeatureSpec("path_length", "Path Length", "Length", "Character length of the URL path."),
    FeatureSpec("query_length", "Query Length", "Length", "Character length of the query string."),
    FeatureSpec("num_dots", "Dot Count", "Characters", "Number of '.' separators across the URL."),
    FeatureSpec("num_hyphens", "Hyphen Count", "Characters", "Number of '-' characters in the URL."),
    FeatureSpec("num_underscores", "Underscore Count", "Characters", "Number of '_' characters in the URL."),
    FeatureSpec("num_slashes", "Slash Count", "Characters", "Number of '/' path separators in the URL."),
    FeatureSpec("num_question_marks", "Question Marks", "Characters", "Number of '?' query delimiters."),
    FeatureSpec("num_equals", "Equals Count", "Characters", "Number of '=' parameter assignments."),
    FeatureSpec("num_at_symbols", "@ Symbol Count", "Obfuscation", "Presence of '@' used to mask real destinations."),
    FeatureSpec("num_ampersands", "Ampersand Count", "Characters", "Number of '&' parameter separators."),
    FeatureSpec("num_percent", "Percent-Encoding Count", "Obfuscation", "Number of '%' encoded sequences."),
    FeatureSpec("num_digits", "Digit Count", "Composition", "Total numeric digits in the URL."),
    FeatureSpec("digit_ratio", "Digit Ratio", "Composition", "Proportion of URL characters that are digits."),
    FeatureSpec("special_char_ratio", "Special Char Ratio", "Composition", "Proportion of non-alphanumeric characters."),
    FeatureSpec("is_https", "HTTPS Scheme", "Protocol", "1 if URL uses HTTPS, 0 otherwise."),
    FeatureSpec("has_ip_address", "Raw IP Host", "Host", "1 if hostname is an IPv4/IPv6/integer IP literal."),
    FeatureSpec("has_port", "Explicit Port", "Host", "1 if an explicit port number is present."),
    FeatureSpec("has_userinfo", "Userinfo in Authority", "Obfuscation", "1 if userinfo precedes '@' before hostname."),
    FeatureSpec("subdomain_count", "Subdomain Count", "Host", "Estimated number of subdomain levels."),
    FeatureSpec("hostname_hyphen_count", "Host Hyphens", "Host", "Number of '-' characters inside the hostname."),
    FeatureSpec("hostname_digit_count", "Host Digits", "Host", "Number of numeric digits inside the hostname."),
    FeatureSpec("tld_length", "TLD Length", "Host", "Character length of the top-level domain label."),
    FeatureSpec("is_suspicious_tld", "High-Risk TLD", "Reputation", "1 if TLD is commonly abused in phishing."),
    FeatureSpec("is_shortener", "URL Shortener", "Obfuscation", "1 if hostname matches a known URL shortener."),
    FeatureSpec("has_double_slash_in_path", "Double-Slash Redirect", "Obfuscation", "1 if '//' appears inside path or query."),
    FeatureSpec("has_punycode", "Punycode / IDN", "Obfuscation", "1 if hostname uses 'xn--' homograph encoding."),
    FeatureSpec("suspicious_keyword_count", "Phishing Keywords", "Lexical", "Count of high-risk social-engineering tokens."),
    FeatureSpec("url_entropy", "URL Shannon Entropy", "Entropy", "Character randomness across the full URL."),
    FeatureSpec("hostname_entropy", "Host Shannon Entropy", "Entropy", "Character randomness of the hostname."),
    FeatureSpec("path_depth", "Path Depth", "Structure", "Number of non-empty path segments."),
)

FEATURE_NAMES: tuple[str, ...] = tuple(spec.name for spec in FEATURE_SPECS)


def shannon_entropy(text: str) -> float:
    """Compute Shannon entropy (bits/char) of a string."""
    if not text:
        return 0.0
    length = len(text)
    counts = Counter(text)
    return float(-sum((c / length) * math.log2(c / length) for c in counts.values()))


def _normalize_and_split(raw_url: str):
    """Validate, normalize, and urlsplit a URL string once without network calls."""
    if not isinstance(raw_url, str):
        raise ValueError("URL must be a string.")
    cleaned = raw_url.strip()
    if not cleaned:
        raise ValueError("URL cannot be empty.")
    if _WHITESPACE_OR_NULL_RE.search(cleaned):
        raise ValueError("URL contains whitespace or invalid control characters.")

    lowered = cleaned.lower()
    if lowered.startswith(("javascript:", "data:", "vbscript:", "file:", "mailto:", "tel:")):
        scheme = lowered.split(":", 1)[0]
        raise ValueError(f"Unsupported URL scheme '{scheme}'. Only http and https are supported.")

    if not lowered.startswith(("http://", "https://")):
        # If the user entered a bare domain/path (e.g., "example.com/login"),
        # default to http:// so urlsplit parses hostname/path consistently.
        if "://" in lowered:
            scheme = lowered.split("://", 1)[0]
            if scheme not in {"http", "https"}:
                raise ValueError(f"Unsupported URL scheme '{scheme}'. Only http and https are supported.")
        cleaned = f"http://{cleaned}"

    parsed = urlsplit(cleaned)
    if not parsed.hostname:
        raise ValueError("URL does not contain a valid hostname.")
    try:
        _ = parsed.port
    except ValueError as exc:
        raise ValueError("URL contains an invalid port number.") from exc
    return cleaned, parsed


def normalize_url(raw_url: str) -> str:
    """Validate and normalize a URL string without making any network calls."""
    cleaned, _ = _normalize_and_split(raw_url)
    return cleaned


def _is_ip_host(hostname: str) -> bool:
    """Return True if hostname is an IPv4, IPv6, integer, or hex IP literal."""
    if not hostname:
        return False
    host = hostname.strip("[]")
    # Fast-path guard: domain names starting with a-z and lacking ':' cannot be IPv4/IPv6/int/hex IPs
    first = host[0]
    if not (first.isdigit() or ":" in host):
        return False
    try:
        ipaddress.ip_address(host)
        return True
    except ValueError:
        pass
    # Catch single-integer or hex IP representations (e.g., http://2130706433)
    return bool(_HEX_OR_INT_IP_RE.match(host))


def _extract_port_flag(netloc: str) -> int:
    """Safely check if an explicit port is specified in netloc."""
    authority = netloc.rsplit("@", 1)[-1]
    if authority.startswith("["):
        # IPv6 literal: [::1]:8080
        closing = authority.find("]")
        if closing != -1 and ":" in authority[closing + 1:]:
            return 1
        return 0
    return 1 if ":" in authority else 0


def extract_url_features(raw_url: str) -> dict[str, float]:
    """Extract all static lexical and structural features for one URL.

    Raises:
        ValueError: If `raw_url` is empty, malformed, or uses a non-HTTP(S) scheme.
    """
    url, parsed = _normalize_and_split(raw_url)

    hostname = (parsed.hostname or "").lower().rstrip(".")
    netloc = parsed.netloc.lower()
    path = parsed.path or ""
    query = parsed.query or ""
    scheme = (parsed.scheme or "").lower()

    url_len = len(url)
    num_digits = sum(url.count(d) for d in "0123456789")
    num_alnum = len(_NON_ALNUM_RE.sub("", url))
    num_special = url_len - num_alnum

    is_ip = 1 if _is_ip_host(hostname) else 0
    host_labels = [lbl for lbl in hostname.split(".") if lbl] if hostname else []

    if is_ip or len(host_labels) <= 1:
        tld = ""
        subdomain_count = 0
    else:
        tld = host_labels[-1]
        subdomain_count = max(0, len(host_labels) - 2)

    # Check suspicious keywords across host + path + query tokens and substrings
    inspect_surface = f"{hostname}{path}?{query}".lower()
    tokens = set(_TOKEN_SPLIT_RE.split(inspect_surface))
    keyword_hits = sum(
        1 for kw in SUSPICIOUS_KEYWORDS
        if kw in tokens or kw in inspect_surface
    )

    path_segments = [seg for seg in path.split("/") if seg]
    has_userinfo = 1 if "@" in netloc else 0
    has_double_slash_path = 1 if "//" in f"{path}?{query}" else 0
    has_punycode = 1 if "xn--" in hostname else 0

    features: dict[str, float] = {
        "url_length": float(url_len),
        "hostname_length": float(len(hostname)),
        "path_length": float(len(path)),
        "query_length": float(len(query)),
        "num_dots": float(url.count(".")),
        "num_hyphens": float(url.count("-")),
        "num_underscores": float(url.count("_")),
        "num_slashes": float(url.count("/")),
        "num_question_marks": float(url.count("?")),
        "num_equals": float(url.count("=")),
        "num_at_symbols": float(url.count("@")),
        "num_ampersands": float(url.count("&")),
        "num_percent": float(url.count("%")),
        "num_digits": float(num_digits),
        "digit_ratio": float(round(num_digits / url_len, 6)) if url_len else 0.0,
        "special_char_ratio": float(round(num_special / url_len, 6)) if url_len else 0.0,
        "is_https": 1.0 if scheme == "https" else 0.0,
        "has_ip_address": float(is_ip),
        "has_port": float(_extract_port_flag(netloc)),
        "has_userinfo": float(has_userinfo),
        "subdomain_count": float(subdomain_count),
        "hostname_hyphen_count": float(hostname.count("-")),
        "hostname_digit_count": float(sum(hostname.count(d) for d in "0123456789")),
        "tld_length": float(len(tld)),
        "is_suspicious_tld": 1.0 if tld in SUSPICIOUS_TLDS else 0.0,
        "is_shortener": 1.0 if hostname in URL_SHORTENERS else 0.0,
        "has_double_slash_in_path": float(has_double_slash_path),
        "has_punycode": float(has_punycode),
        "suspicious_keyword_count": float(keyword_hits),
        "url_entropy": float(round(shannon_entropy(url), 6)),
        "hostname_entropy": float(round(shannon_entropy(hostname), 6)),
        "path_depth": float(len(path_segments)),
    }
    return features


def features_to_vector(feature_dict: dict[str, float]) -> np.ndarray:
    """Convert a feature dict into a 2D NumPy array ordered by FEATURE_NAMES."""
    return np.array([[feature_dict[name] for name in FEATURE_NAMES]], dtype=np.float64)


def batch_extract_features(
    urls: list[str] | pd.Series,
    progress_every: int = 0,
) -> tuple[pd.DataFrame, list[int]]:
    """Extract features for a sequence of URLs, skipping invalid rows cleanly.

    Returns:
        (feature_df, valid_indices) where `feature_df` has columns ordered by
        `FEATURE_NAMES`, and `valid_indices` contains positional indices of URLs
        that succeeded validation and extraction.
    """
    rows: list[list[float]] = []
    valid_indices: list[int] = []
    feature_order = FEATURE_NAMES

    for idx, raw_url in enumerate(urls):
        if progress_every and idx > 0 and idx % progress_every == 0:
            print(f"[INFO]   Processed {idx:,} URLs ...", flush=True)
        try:
            feats = extract_url_features(str(raw_url))
        except ValueError:
            continue
        rows.append([feats[name] for name in feature_order])
        valid_indices.append(idx)

    feature_df = pd.DataFrame(rows, columns=list(FEATURE_NAMES), dtype=np.float64)
    return feature_df, valid_indices


def describe_url_signals(raw_url: str) -> dict[str, Any]:
    """Return parsed metadata + full feature dict + security indicators for UI display."""
    normalized = normalize_url(raw_url)
    parsed = urlsplit(normalized)
    features = extract_url_features(normalized)

    indicators: list[dict[str, str]] = []
    if features["is_https"] == 0.0:
        indicators.append({"severity": "medium", "text": "Unencrypted HTTP scheme (no TLS/HTTPS)"})
    else:
        indicators.append({"severity": "safe", "text": "Uses HTTPS scheme"})

    if features["has_ip_address"] == 1.0:
        indicators.append({"severity": "high", "text": "Hostname is a raw IP address instead of a domain"})
    if features["has_userinfo"] == 1.0 or features["num_at_symbols"] > 0:
        indicators.append({"severity": "high", "text": "Contains '@' / userinfo credential-masking pattern"})
    if features["has_punycode"] == 1.0:
        indicators.append({"severity": "high", "text": "Punycode ('xn--') domain detected (possible IDN homograph)"})
    if features["is_suspicious_tld"] == 1.0:
        indicators.append({"severity": "medium", "text": "Top-level domain is on the high-risk TLD watchlist"})
    if features["is_shortener"] == 1.0:
        indicators.append({"severity": "medium", "text": "Known URL shortener domain obscures final target"})
    if features["has_double_slash_in_path"] == 1.0:
        indicators.append({"severity": "medium", "text": "Extra '//' sequence in path/query (redirect indicator)"})
    if features["suspicious_keyword_count"] >= 2:
        indicators.append({
            "severity": "high",
            "text": f"Contains {int(features['suspicious_keyword_count'])} high-risk phishing/auth keywords",
        })
    elif features["suspicious_keyword_count"] == 1:
        indicators.append({"severity": "low", "text": "Contains 1 authentication/brand keyword"})
    if features["subdomain_count"] >= 3:
        indicators.append({
            "severity": "medium",
            "text": f"Deep subdomain nesting ({int(features['subdomain_count'])} subdomains)",
        })
    if features["url_length"] > 75:
        indicators.append({
            "severity": "low",
            "text": f"Long URL ({int(features['url_length'])} chars) often used to hide domain",
        })

    spec_map = {spec.name: spec for spec in FEATURE_SPECS}
    feature_breakdown = [
        {
            "name": name,
            "label": spec_map[name].label,
            "category": spec_map[name].category,
            "description": spec_map[name].description,
            "value": features[name],
        }
        for name in FEATURE_NAMES
    ]

    return {
        "normalized_url": normalized,
        "parsed": {
            "scheme": parsed.scheme,
            "hostname": parsed.hostname or "",
            "path": parsed.path or "/",
            "query": parsed.query or "",
        },
        "features": features,
        "feature_breakdown": feature_breakdown,
        "indicators": indicators,
    }
