"""Deterministic 384-dim L2-normalized embeddings for reproducible retrieval benchmarks."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

from reranklab.config import EMBEDDING_DIM

_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.\-/%]*")

# Domain concept clusters give deterministic dense vectors semantic proximity across paraphrases
# while preserving exact-identifier weakness on contextless raw chunks.
_CONCEPT_CLUSTERS: dict[str, tuple[str, ...]] = {
    "latency": ("latency", "delay", "p95", "p99", "slowdown", "response", "millisecond", "ms", "timeout"),
    "sla": ("sla", "service", "uptime", "availability", "guarantee", "commitment", "credit", "credits"),
    "penalty": ("penalty", "penalties", "fee", "fees", "overage", "surcharge", "fine", "cap", "deduction"),
    "threshold": ("threshold", "limit", "quota", "ceiling", "cap", "burst", "rate", "exceeded", "hits"),
    "failover": ("failover", "redundancy", "replica", "standby", "recovery", "rto", "rpo", "outage", "downtime"),
    "database": ("postgres", "postgresql", "pool", "connection", "pgbouncer", "socket", "exhaustion", "deadlock"),
    "cache": ("redis", "cache", "eviction", "ttl", "memory", "lru", "flush", "stale"),
    "security": ("hmac", "signature", "sha256", "secret", "auth", "token", "tls", "encryption", "header"),
    "privacy": ("gdpr", "breach", "notification", "supervisory", "dpa", "controller", "processor", "subprocessor"),
    "billing": ("invoice", "billing", "withholding", "vat", "tax", "sepa", "settlement", "chargeback", "refund"),
    "retry": ("retry", "backoff", "jitter", "idempotency", "duplicate", "replay", "webhook", "delivery"),
    "pagination": ("cursor", "pagination", "offset", "page", "snapshot", "ordering", "next"),
    "tier": ("tier", "enterprise", "plan", "standard", "basic", "premium", "acme"),
    "amendment": ("schedule", "amendment", "addendum", "effective", "revised", "updated", "after", "quarter"),
}

_TERM_TO_CONCEPT: dict[str, list[str]] = {}
for _concept, _members in _CONCEPT_CLUSTERS.items():
    for _m in _members:
        _TERM_TO_CONCEPT.setdefault(_m, []).append(_concept)


def tokenize_for_embedding(text: str) -> list[str]:
    out: list[str] = []
    for raw in _TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".,;:")
        if not cleaned:
            continue
        out.append(cleaned)
        # Also split composite identifiers so dense vectors see partial terms without over-weighting codes
        if any(sep in cleaned for sep in ("-", "_", ".")):
            for part in re.split(r"[-_.]", cleaned):
                if len(part) >= 2:
                    out.append(part)
    return out


def _hash_feature(feature: str, dim: int = EMBEDDING_DIM) -> tuple[int, float]:
    digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
    raw_int = int.from_bytes(digest[:4], "little")
    bucket = raw_int % dim
    sign = 1.0 if (digest[4] & 1) == 0 else -1.0
    return bucket, sign


def embed_text(text: str) -> list[float]:
    """Compute a deterministic L2-normalized 384-dim feature-hashed embedding vector."""
    vec = [0.0] * EMBEDDING_DIM
    tokens = tokenize_for_embedding(text)
    if not tokens:
        return vec

    counts = Counter(tokens)
    for tok, tf in counts.items():
        if len(tok) < 2 and not tok.isdigit():
            continue
        weight = 1.0 + math.log1p(tf)
        idx, sign = _hash_feature(f"u:{tok}")
        vec[idx] += sign * weight * 1.15

        # Character trigrams capture stems and subword overlap
        if len(tok) >= 4:
            padded = f"<{tok}>"
            for pos in range(len(padded) - 2):
                tri = padded[pos : pos + 3]
                t_idx, t_sign = _hash_feature(f"g:{tri}")
                vec[t_idx] += t_sign * weight * 0.25

        # Semantic concept expansion bridges paraphrases
        for concept in _TERM_TO_CONCEPT.get(tok, ()):
            c_idx, c_sign = _hash_feature(f"c:{concept}")
            vec[c_idx] += c_sign * weight * 0.95

    # Local bigrams capture short technical phrases
    for left, right in zip(tokens, tokens[1:], strict=False):
        if len(left) >= 2 and len(right) >= 2:
            b_idx, b_sign = _hash_feature(f"b:{left}_{right}")
            vec[b_idx] += b_sign * 0.7

    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 1e-12:
        return [0.0] * EMBEDDING_DIM
    return [round(v / norm, 6) for v in vec]


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return dot / (na * nb)


def format_pgvector(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.6f}" for v in vec) + "]"
