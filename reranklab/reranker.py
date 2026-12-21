"""Two-stage pairwise cross-feature reranker with optional Cohere and Gemini providers."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from reranklab.bm25 import BM25Index, extract_query_terms, tokenize_lexical
from reranklab.config import DENSE_NORM_OFFSET, DENSE_NORM_SCALE, RERANK_WEIGHTS, Settings
from reranklab.models import ExternalRerankOutput, RerankBreakdown, RerankerMode

_CODE_RE = re.compile(r"\b(?:[A-Za-z]{2,}[_-][A-Za-z0-9][A-Za-z0-9_-]*|X-[A-Za-z][A-Za-z0-9-]+|Art\.\s*\d+|v\d+\.\d+(?:\.\d+)?)\b")
_CONSTRAINT_RE = re.compile(
    r"\b(?:\d+(?:\.\d+)?%|\d+(?:ms|s|m|h|d)|Q[1-4]|\d{3,4}|"
    r"\d+(?:\.\d+)?\s*(?:business\s+days?|calendar\s+days?|days?|hours?|minutes?|seconds?|weeks?|months?|years?))\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class RerankCandidate:
    chunk_id: str
    doc_title: str
    section_path: str
    context_prefix: str
    raw_text: str
    enriched_text: str
    entities: list[str]
    contextual_dense: float
    contextual_rrf: float


@dataclass(frozen=True)
class RerankResult:
    scores: dict[str, float]
    breakdowns: dict[str, RerankBreakdown]
    active_mode: RerankerMode
    fallback_reason: str | None = None


def _extract_codes(text: str) -> set[str]:
    return {re.sub(r"\s+", " ", m).lower() for m in _CODE_RE.findall(text)}


def _extract_constraints(text: str) -> set[str]:
    raw = {re.sub(r"\s+", "", m).lower() for m in _CONSTRAINT_RE.findall(text)}
    expanded = set(raw)
    for item in raw:
        num = re.match(r"(\d+(?:\.\d+)?)", item)
        if num:
            expanded.add(num.group(1))
    return expanded


def _phrase_proximity_score(query_terms: list[str], doc_tokens: list[str]) -> float:
    if not query_terms or not doc_tokens:
        return 0.0
    if len(query_terms) == 1:
        return 1.0 if query_terms[0] in doc_tokens else 0.0

    # Bigram exact hits
    q_bigrams = list(zip(query_terms, query_terms[1:], strict=False))
    d_bigrams = set(zip(doc_tokens, doc_tokens[1:], strict=False))
    bigram_ratio = sum(1 for bg in q_bigrams if bg in d_bigrams) / max(len(q_bigrams), 1)

    # Compactness of matched query term positions
    positions: dict[str, list[int]] = {}
    q_set = set(query_terms)
    for idx, tok in enumerate(doc_tokens):
        if tok in q_set:
            positions.setdefault(tok, []).append(idx)

    if len(positions) <= 1:
        span_score = 0.0
    else:
        first_hits = sorted(pos[0] for pos in positions.values())
        span = max(first_hits) - min(first_hits) + 1
        ideal = len(positions)
        span_score = min(1.0, ideal / max(span, 1))
        # Also reward tight cluster around median matched token
        best_window = span
        all_hits = sorted((pos, term) for term, plist in positions.items() for pos in plist)
        if len(all_hits) >= 2:
            left = 0
            counts: dict[str, int] = {}
            target = len(positions)
            for right in range(len(all_hits)):
                t_r = all_hits[right][1]
                counts[t_r] = counts.get(t_r, 0) + 1
                while len(counts) == target and left <= right:
                    win = all_hits[right][0] - all_hits[left][0] + 1
                    if win < best_window:
                        best_window = win
                    t_l = all_hits[left][1]
                    counts[t_l] -= 1
                    if counts[t_l] == 0:
                        del counts[t_l]
                    left += 1
            span_score = max(span_score, min(1.0, ideal / max(best_window, 1)))

    return round(min(1.0, 0.55 * bigram_ratio + 0.45 * span_score), 6)


def score_deterministic(
    query: str,
    candidates: list[RerankCandidate],
    bm25_ctx: BM25Index,
) -> RerankResult:
    """Compute calibrated pairwise cross-feature rerank scores and explanations."""
    q_terms = extract_query_terms(query)
    q_codes = _extract_codes(query)
    q_constraints = _extract_constraints(query)

    # Also treat uppercase single tokens like SLA, DPA, GDPR, API, TTL as high-value acronyms
    q_acronyms = {m.lower() for m in re.findall(r"\b[A-Z]{2,6}\b", query)}
    q_identifiers = q_codes | q_acronyms
    has_query_identifiers = bool(q_identifiers)

    total_idf = sum(max(bm25_ctx.term_idf(t), 0.25) for t in q_terms) if q_terms else 0.0

    scores: dict[str, float] = {}
    breakdowns: dict[str, RerankBreakdown] = {}

    for cand in candidates:
        enriched_lower = cand.enriched_text.lower()
        header_lower = f"{cand.doc_title} {cand.section_path} {' '.join(cand.entities)}".lower()

        d_tokens = tokenize_lexical(cand.enriched_text, drop_stopwords=True)
        d_set = set(d_tokens)
        h_set = set(tokenize_lexical(header_lower, drop_stopwords=True))

        matched_terms = [t for t in q_terms if t in d_set]

        # 1. Exact identifier/code match
        if q_identifiers:
            c_codes = _extract_codes(cand.enriched_text) | {e.lower() for e in cand.entities}
            hits = 0.0
            for ident in q_identifiers:
                if ident in c_codes or re.search(rf"(?<![a-z0-9]){re.escape(ident)}(?![a-z0-9])", enriched_lower):
                    hits += 1.0
            exact_id_match = hits / len(q_identifiers)
        else:
            exact_id_match = len(matched_terms) / max(len(q_terms), 1)

        # 2. Phrase proximity across contextualized candidate
        phrase_proximity = _phrase_proximity_score(q_terms, d_tokens)

        # 3. IDF-weighted query term coverage
        if total_idf > 0.0:
            covered_idf = sum(max(bm25_ctx.term_idf(t), 0.25) for t in matched_terms)
            idf_coverage = min(1.0, covered_idf / total_idf)
        else:
            idf_coverage = 0.0

        # 4. Header / section path / entity alignment
        if q_terms:
            header_hits = sum(1 for t in q_terms if t in h_set)
            section_alignment = min(1.0, header_hits / max(min(len(q_terms), 5), 1))
        else:
            section_alignment = 0.0

        # 5. Contextual dense cosine similarity normalized to [0, 1]
        contextual_dense = max(0.0, min(1.0, (cand.contextual_dense + DENSE_NORM_OFFSET) / DENSE_NORM_SCALE))

        # 6. Numeric/constraint match (%, durations, quarters, status codes)
        if q_constraints:
            c_constraints = _extract_constraints(cand.enriched_text)
            c_hits = len(q_constraints & c_constraints)
            constraint_match = c_hits / len(q_constraints)
        else:
            constraint_match = 0.0

        weighted = (
            RERANK_WEIGHTS["exact_id_match"] * exact_id_match
            + RERANK_WEIGHTS["phrase_proximity"] * phrase_proximity
            + RERANK_WEIGHTS["idf_coverage"] * idf_coverage
            + RERANK_WEIGHTS["section_alignment"] * section_alignment
            + RERANK_WEIGHTS["contextual_dense"] * contextual_dense
            + RERANK_WEIGHTS["constraint_match"] * constraint_match
        )
        # Keep weighted_total strictly equal to the sum of the 6 visible features;
        # callers tie-break equal scores using Stage-1 contextual RRF.
        total = round(min(1.0, weighted), 6)

        scores[cand.chunk_id] = total
        breakdowns[cand.chunk_id] = RerankBreakdown(
            exact_id_match=round(exact_id_match, 4),
            has_query_identifiers=has_query_identifiers,
            phrase_proximity=round(phrase_proximity, 4),
            idf_coverage=round(idf_coverage, 4),
            section_alignment=round(section_alignment, 4),
            contextual_dense=round(contextual_dense, 4),
            constraint_match=round(constraint_match, 4),
            weighted_total=total,
            matched_terms=matched_terms[:10],
        )

    return RerankResult(
        scores=scores,
        breakdowns=breakdowns,
        active_mode="deterministic",
    )


async def _rerank_cohere(
    query: str,
    candidates: list[RerankCandidate],
    api_key: str,
) -> dict[str, float]:
    docs = [c.enriched_text[:1800] for c in candidates]
    payload = {
        "model": "rerank-v3.5",
        "query": query,
        "documents": docs,
        "top_n": len(docs),
    }
    async with httpx.AsyncClient(timeout=5.0) as client:
        resp = await client.post(
            "https://api.cohere.com/v2/rerank",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
        )
        resp.raise_for_status()
        parsed = ExternalRerankOutput.model_validate(resp.json())
        out: dict[str, float] = {}
        for item in parsed.results:
            if 0 <= item.index < len(candidates):
                out[candidates[item.index].chunk_id] = round(item.relevance_score, 6)
        if not out:
            raise ValueError("Empty Cohere rerank response.")
        return out


async def _rerank_gemini(
    query: str,
    candidates: list[RerankCandidate],
    api_key: str,
    model: str,
) -> dict[str, float]:
    numbered = "\n".join(
        f"[{idx}] {c.enriched_text[:500].replace(chr(10), ' ')}"
        for idx, c in enumerate(candidates)
    )
    prompt = (
        "Score how directly each document chunk answers the query from 0.0 to 1.0. "
        'Respond strictly as JSON: {"results": [{"index": 0, "relevance_score": 0.92}]}.\n'
        f"Query: {query}\n\nChunks:\n{numbered}"
    )
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "responseMimeType": "application/json",
        },
    }
    async with httpx.AsyncClient(timeout=6.0) as client:
        resp = await client.post(
            url,
            headers={"x-goog-api-key": api_key},
            json=payload,
        )
        resp.raise_for_status()
        raw = resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        parsed = ExternalRerankOutput.model_validate(json.loads(raw))
        out: dict[str, float] = {}
        for item in parsed.results:
            if 0 <= item.index < len(candidates):
                out[candidates[item.index].chunk_id] = round(item.relevance_score, 6)
        if not out:
            raise ValueError("Empty Gemini rerank response.")
        return out


async def rerank_candidates(
    query: str,
    candidates: list[RerankCandidate],
    bm25_ctx: BM25Index,
    requested_mode: RerankerMode,
    settings: Settings,
) -> RerankResult:
    """Run deterministic reranker or optional external Cohere/Gemini reranker with safe fallback."""
    det = score_deterministic(query, candidates, bm25_ctx)
    if not candidates or requested_mode == "deterministic":
        return det

    if requested_mode == "cohere":
        if not settings.cohere_api_key:
            return RerankResult(
                scores=det.scores,
                breakdowns=det.breakdowns,
                active_mode="deterministic",
                fallback_reason="COHERE_API_KEY not configured; used deterministic pairwise reranker.",
            )
        try:
            ext_scores = await _rerank_cohere(query, candidates, settings.cohere_api_key)
        except Exception:
            return RerankResult(
                scores=det.scores,
                breakdowns=det.breakdowns,
                active_mode="deterministic",
                fallback_reason="Cohere rerank request failed; used deterministic pairwise reranker.",
            )
    else:
        if not settings.gemini_api_key:
            return RerankResult(
                scores=det.scores,
                breakdowns=det.breakdowns,
                active_mode="deterministic",
                fallback_reason="GEMINI_API_KEY not configured; used deterministic pairwise reranker.",
            )
        try:
            ext_scores = await _rerank_gemini(
                query,
                candidates,
                settings.gemini_api_key,
                settings.gemini_model,
            )
        except Exception:
            return RerankResult(
                scores=det.scores,
                breakdowns=det.breakdowns,
                active_mode="deterministic",
                fallback_reason="Gemini rerank request failed; used deterministic pairwise reranker.",
            )

    merged_scores: dict[str, float] = {}
    merged_breakdowns: dict[str, RerankBreakdown] = {}
    for cand in candidates:
        base_bd = det.breakdowns[cand.chunk_id]
        ext = ext_scores.get(cand.chunk_id)
        omitted = ext is None
        final_score = round(ext, 6) if ext is not None else 0.0
        merged_scores[cand.chunk_id] = final_score
        merged_breakdowns[cand.chunk_id] = base_bd.model_copy(
            update={
                "external_score": ext,
                "external_omitted": omitted,
                "weighted_total": final_score,
            }
        )

    return RerankResult(
        scores=merged_scores,
        breakdowns=merged_breakdowns,
        active_mode=requested_mode,
    )
