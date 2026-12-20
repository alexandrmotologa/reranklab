"""Pure-Python Okapi BM25 scorer with technical identifier-preserving tokenization."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "if", "then", "else", "for", "of", "in", "on",
        "at", "to", "by", "as", "is", "are", "was", "were", "be", "been", "being", "it",
        "its", "that", "this", "these", "those", "with", "from", "into", "over", "under",
        "up", "down", "out", "off", "about", "what", "which", "who", "whom", "when", "where",
        "why", "how", "do", "does", "did", "can", "could", "will", "would", "should", "may",
        "might", "have", "has", "had", "our", "your", "their", "my", "we", "you", "they",
        "not", "no", "so", "than", "too", "very", "just", "happens", "happen", "there",
    }
)

_LEX_TOKEN_RE = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_.\-/%]*")


def tokenize_lexical(text: str, drop_stopwords: bool = True) -> list[str]:
    """Tokenize text while keeping codes, SKUs, versions, and percentages intact."""
    tokens: list[str] = []
    for raw in _LEX_TOKEN_RE.findall(text.lower()):
        cleaned = raw.strip(".,;:")
        if not cleaned:
            continue
        if drop_stopwords and cleaned in STOPWORDS:
            continue
        tokens.append(cleaned)
        # Emit sub-tokens for hyphenated/underscored identifiers so partial matches still count
        if "-" in cleaned or "_" in cleaned:
            for part in re.split(r"[-_]", cleaned):
                if len(part) >= 2 and (not drop_stopwords or part not in STOPWORDS):
                    tokens.append(part)
        # Emit bare numeric form alongside percent sign (e.g. 15% -> 15)
        if cleaned.endswith("%") and len(cleaned) > 1:
            tokens.append(cleaned[:-1])
    return tokens


def extract_query_terms(query: str) -> list[str]:
    """Return unique ordered non-stopword lexical query terms."""
    terms = tokenize_lexical(query, drop_stopwords=True)
    return list(dict.fromkeys(terms))


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator approximating BPE word/punctuation split."""
    if not text:
        return 0
    return max(1, len(re.findall(r"[a-zA-Z0-9]+|[^\sa-zA-Z0-9]", text)))


@dataclass
class BM25Index:
    doc_ids: list[str]
    doc_tfs: list[Counter[str]]
    doc_lens: list[int]
    avgdl: float
    idf: dict[str, float]
    k1: float = 1.5
    b: float = 0.75

    @classmethod
    def build(
        cls,
        documents: list[tuple[str, str]],
        k1: float = 1.5,
        b: float = 0.75,
    ) -> BM25Index:
        doc_ids: list[str] = []
        doc_tfs: list[Counter[str]] = []
        doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for doc_id, text in documents:
            toks = tokenize_lexical(text, drop_stopwords=True)
            tf = Counter(toks)
            doc_ids.append(doc_id)
            doc_tfs.append(tf)
            doc_lens.append(len(toks))
            for term in tf:
                df[term] += 1

        n_docs = len(doc_ids)
        avgdl = (sum(doc_lens) / n_docs) if n_docs > 0 else 0.0
        idf: dict[str, float] = {}
        for term, doc_freq in df.items():
            idf[term] = math.log(((n_docs - doc_freq + 0.5) / (doc_freq + 0.5)) + 1.0)

        return cls(
            doc_ids=doc_ids,
            doc_tfs=doc_tfs,
            doc_lens=doc_lens,
            avgdl=avgdl,
            idf=idf,
            k1=k1,
            b=b,
        )

    def score_all(self, query: str) -> dict[str, float]:
        q_terms = extract_query_terms(query)
        if not q_terms or not self.doc_ids or self.avgdl <= 0.0:
            return {}

        scores: dict[str, float] = {}
        for doc_id, tf, dl in zip(self.doc_ids, self.doc_tfs, self.doc_lens, strict=True):
            total = 0.0
            for term in q_terms:
                freq = tf.get(term, 0)
                if freq <= 0:
                    continue
                term_idf = self.idf.get(term, 0.0)
                denom = freq + self.k1 * (1.0 - self.b + self.b * (dl / self.avgdl))
                if denom > 0.0:
                    total += term_idf * ((freq * (self.k1 + 1.0)) / denom)
            if total > 0.0:
                scores[doc_id] = round(total, 6)
        return scores

    def term_idf(self, term: str) -> float:
        return self.idf.get(term, 0.0)
