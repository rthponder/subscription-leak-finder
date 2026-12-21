"""Hybrid merchant entity resolution (Pillar 2).

Two-stage pipeline:
1. Payment-processor & descriptor stripping (PAYPAL *, SQ *, STRIPE*, SP *, TLDs,
   reference codes, dates, and generic corporate/plan suffixes).
2. Vectorized character n-gram TF-IDF cosine similarity + token-containment
   agglomerative clustering (average linkage to prevent transitive chaining),
   with optional borderline-pair reporting for gated LLM disambiguation.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Iterable

import numpy as np

# Payment-processor and gateway prefixes stripped before brand extraction
_PROCESSOR_PREFIX_RE = re.compile(
    r"^\s*(?:paypal|pp|sq|square|stripe|sp|tst|toast|google|amzn\s+mktp|chk\s+crd|pos|ach|dbt)\s*[\*\-\s]+\s*",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"\b\d{1,4}[/-]\d{1,2}(?:[/-]\d{1,4})?\b")
_REF_CODE_RE = re.compile(r"\b[a-z]?\d{3,}\b", re.IGNORECASE)
_TLD_RE = re.compile(r"\.(?:com|so|app|io|net|org|co|ai)\b", re.IGNORECASE)
_NON_ALPHA_RE = re.compile(r"[^a-z\s]")
_MULTI_SPACE_RE = re.compile(r"\s+")

# Generic corporate, billing, plan, and location suffixes stripped when brand tokens remain
_DESCRIPTOR_STOPWORDS = {
    "inc",
    "llc",
    "ltd",
    "corp",
    "co",
    "labs",
    "software",
    "systems",
    "interactive",
    "technologies",
    "tech",
    "usa",
    "us",
    "san",
    "fran",
    "sf",
    "ca",
    "ny",
    "bill",
    "billing",
    "digital",
    "subscription",
    "subs",
    "sub",
    "premium",
    "plus",
    "professional",
    "plan",
    "membership",
    "qtrly",
    "monthly",
    "annual",
    "creative",
    "cld",
    "online",
    "payment",
    "autopay",
    "recurring",
    "debit",
    "card",
    "purchase",
    "app",
    "svcs",
    "services",
    "service",
    "usage",
    "cycle",
    "one",
}

# Minimal acronym map ONLY for non-overlapping abbreviations that share few n-grams
_ACRONYM_MAP: dict[str, str] = {
    "nflx": "netflix",
    "nytimes": "nyt",
    "new york times": "nyt",
    "apple": "apple icloud",
    "apple icloud": "apple icloud",
    "icloud": "apple icloud",
    "aws": "aws",
    "aws cloud": "aws",
    "amazon web": "aws",
    "amazon web services": "aws",
    "amzn prime": "amazon prime",
}


def clean_descriptor(description: str) -> str:
    """Clean a raw bank statement descriptor into a normalized merchant key."""
    text = str(description).strip()
    # Strip known payment-processor prefixes (repeat once for chained prefixes like "PAYPAL *SQ *...")
    for _ in range(2):
        stripped = _PROCESSOR_PREFIX_RE.sub("", text)
        if stripped == text:
            break
        text = stripped

    text = text.lower()
    text = _DATE_RE.sub(" ", text)
    text = _TLD_RE.sub(" ", text)
    text = _REF_CODE_RE.sub(" ", text)
    text = _NON_ALPHA_RE.sub(" ", text)
    tokens = [t for t in _MULTI_SPACE_RE.sub(" ", text).strip().split() if t]
    if not tokens:
        return ""

    full_phrase = " ".join(tokens)
    if full_phrase in _ACRONYM_MAP:
        return _ACRONYM_MAP[full_phrase]

    filtered = [t for t in tokens if t not in _DESCRIPTOR_STOPWORDS]
    cleaned = " ".join(filtered) if filtered else full_phrase

    if cleaned in _ACRONYM_MAP:
        return _ACRONYM_MAP[cleaned]
    if filtered and len(filtered) == 1 and filtered[0] in _ACRONYM_MAP:
        return _ACRONYM_MAP[filtered[0]]
    return cleaned


def _char_ngrams(text: str, n_min: int = 3, n_max: int = 4) -> list[str]:
    padded = f" {text} "
    grams: list[str] = []
    for n in range(n_min, n_max + 1):
        if len(padded) >= n:
            grams.extend(padded[i : i + n] for i in range(len(padded) - n + 1))
    return grams or [text]


def _tfidf_cosine_matrix(names: list[str]) -> np.ndarray:
    """Compute vectorized L2-normalized character n-gram TF-IDF cosine similarity matrix."""
    n_docs = len(names)
    if n_docs == 0:
        return np.zeros((0, 0), dtype=np.float64)

    doc_grams = [Counter(_char_ngrams(name)) for name in names]
    df_counts: Counter[str] = Counter()
    for counts in doc_grams:
        for gram in counts:
            df_counts[gram] += 1

    vocab = {gram: idx for idx, gram in enumerate(df_counts)}
    n_features = len(vocab)
    mat = np.zeros((n_docs, n_features), dtype=np.float64)

    for row_idx, counts in enumerate(doc_grams):
        for gram, tf in counts.items():
            col_idx = vocab[gram]
            idf = math.log((1.0 + n_docs) / (1.0 + df_counts[gram])) + 1.0
            mat[row_idx, col_idx] = (1.0 + math.log(tf)) * idf

    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    mat /= norms
    sim = mat @ mat.T
    return np.clip(sim, 0.0, 1.0)


def _token_containment_matrix(names: list[str]) -> np.ndarray:
    """Compute token-level containment/Jaccard similarity for multi-word brand variants."""
    n = len(names)
    token_sets = [set(name.split()) for name in names]
    sim = np.eye(n, dtype=np.float64)
    for i in range(n):
        ti = token_sets[i]
        if not ti:
            continue
        for j in range(i + 1, n):
            tj = token_sets[j]
            if not tj:
                continue
            inter = ti & tj
            if not inter:
                continue
            # Require at least one substantial shared token (>= 4 chars) to avoid accidental merges
            if max(len(t) for t in inter) < 4:
                continue
            containment = len(inter) / min(len(ti), len(tj))
            jaccard = len(inter) / len(ti | tj)
            score = 0.65 * containment + 0.35 * jaccard
            sim[i, j] = sim[j, i] = score
    return sim


def compute_similarity_matrix(names: list[str]) -> np.ndarray:
    """Hybrid similarity combining char n-gram TF-IDF cosine and token containment."""
    if not names:
        return np.zeros((0, 0), dtype=np.float64)
    tfidf_sim = _tfidf_cosine_matrix(names)
    token_sim = _token_containment_matrix(names)
    return np.maximum(tfidf_sim, 0.55 * tfidf_sim + 0.45 * token_sim)


def resolve_entities(
    descriptions: Iterable[str],
    *,
    similarity_threshold: float = 0.72,
    borderline_low: float = 0.55,
    extra_aliases: dict[str, str] | None = None,
) -> tuple[dict[str, str], list[tuple[str, str, float]]]:
    """Resolve raw merchant descriptions into canonical entity cluster keys.

    Uses average-linkage agglomerative clustering on the hybrid TF-IDF + token
    similarity matrix so clusters stay tight without transitive chaining.

    Args:
        descriptions: Raw or cleaned merchant descriptions.
        similarity_threshold: Minimum average-linkage similarity (0-1) to merge clusters.
        borderline_low: Lower bound for reporting ambiguous pairs for optional LLM gating.
        extra_aliases: Optional pre-resolved overrides (e.g. from cached LLM labels).

    Returns:
        (raw_to_canonical_map, borderline_pairs)
        where borderline_pairs is a list of (name_a, name_b, score).
    """
    raw_list = list(descriptions)
    overrides = {k.strip().lower(): v.strip().lower() for k, v in (extra_aliases or {}).items()}

    raw_to_clean: dict[str, str] = {}
    clean_counts: Counter[str] = Counter()
    for raw in raw_list:
        cleaned = clean_descriptor(raw)
        if cleaned in overrides:
            cleaned = overrides[cleaned]
        raw_to_clean[raw] = cleaned
        if cleaned:
            clean_counts[cleaned] += 1

    unique_names = sorted(clean_counts.keys())
    if not unique_names:
        return {raw: "" for raw in raw_list}, []

    sim = compute_similarity_matrix(unique_names)
    n = len(unique_names)

    # Average-linkage agglomerative clustering
    clusters: list[list[int]] = [[i] for i in range(n)]
    while len(clusters) > 1:
        best_pair: tuple[int, int] | None = None
        best_score = -1.0
        for a in range(len(clusters)):
            for b in range(a + 1, len(clusters)):
                sub = sim[np.ix_(clusters[a], clusters[b])]
                avg_sim = float(sub.mean())
                if avg_sim > best_score:
                    best_score = avg_sim
                    best_pair = (a, b)
        if best_pair is None or best_score < similarity_threshold:
            break
        a, b = best_pair
        clusters[a] = clusters[a] + clusters[b]
        clusters.pop(b)

    # Choose shortest high-frequency canonical label per cluster
    clean_to_canonical: dict[str, str] = {}
    for members in clusters:
        member_names = [unique_names[idx] for idx in members]
        canonical = min(
            member_names,
            key=lambda name: (len(name.split()), -clean_counts[name], len(name), name),
        )
        for name in member_names:
            clean_to_canonical[name] = canonical

    # Collect borderline cross-cluster pairs for optional LLM disambiguation
    borderline_pairs: list[tuple[str, str, float]] = []
    for i in range(n):
        for j in range(i + 1, n):
            if clean_to_canonical[unique_names[i]] == clean_to_canonical[unique_names[j]]:
                continue
            score = float(sim[i, j])
            if borderline_low <= score < similarity_threshold:
                borderline_pairs.append((unique_names[i], unique_names[j], round(score, 3)))
    borderline_pairs.sort(key=lambda item: -item[2])

    raw_to_canonical = {
        raw: clean_to_canonical.get(cleaned, cleaned)
        for raw, cleaned in raw_to_clean.items()
    }
    return raw_to_canonical, borderline_pairs