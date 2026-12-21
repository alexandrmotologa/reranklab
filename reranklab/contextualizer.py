"""Anthropic-style contextual prefix builder (deterministic + optional Gemini LLM)."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

import httpx

from reranklab.config import Settings
from reranklab.models import ContextualPrefixOutput

_ENTITY_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Error codes, SKUs, HTTP/protocol headers, dashed codes (e.g. ERR_PG_4012, TIER-B, SEPA-DD-04, X-Idempotency-Key)
    re.compile(r"\b(?:[A-Z]{2,}[_-][A-Z0-9][A-Z0-9_-]*|X-[A-Za-z][A-Za-z0-9-]+)\b"),
    # Regulatory articles and versions (e.g. Art. 32, GDPR, SOC-2, v2.4)
    re.compile(r"\b(?:Art\.\s*\d+|GDPR|DPA|SLA|RTO|RPO|HMAC-SHA256|SHA-256|v\d+\.\d+(?:\.\d+)?)\b"),
    # Numeric thresholds, durations, percentages, quarters
    re.compile(r"\b(?:\d+(?:\.\d+)?%|\d+(?:ms|s|m|h|d)|Q[1-4]|HTTP\s+\d{3})\b"),
    # Uppercase acronyms (3-6 chars)
    re.compile(r"\b[A-Z]{3,6}\b"),
)

_IGNORED_ACRONYMS: frozenset[str] = frozenset(
    {
        "THE", "AND", "FOR", "NOT", "WITH", "FROM", "THIS", "THAT", "ALL", "ANY", "MUST", "WILL",
        "PDF", "CSV", "RAM", "CPU", "JSON", "POST", "EUR", "NET", "NDA", "CET", "UTC", "URL", "DNS",
    }
)


@dataclass(frozen=True)
class ContextualizedChunk:
    context_prefix: str
    enriched_text: str
    entities: list[str]
    mode: str
    fallback_reason: str | None = None


def extract_entities(
    doc_title: str,
    section_path: str,
    raw_text: str,
    extra_scope: str = "",
    limit: int = 8,
) -> list[str]:
    """Extract technical identifiers, regulatory tags, versions, and thresholds."""
    combined = f"{doc_title} {section_path} {extra_scope} {raw_text}"
    found: list[str] = []
    seen_lower: set[str] = set()

    for pattern in _ENTITY_PATTERNS:
        for match in pattern.findall(combined):
            token = re.sub(r"\s+", " ", match).strip()
            if not token or token in _IGNORED_ACRONYMS:
                continue
            low = token.lower()
            if low not in seen_lower:
                seen_lower.add(low)
                found.append(token)
            if len(found) >= limit:
                return found
    return found


def build_deterministic_prefix(
    doc_title: str,
    section_path: str,
    raw_text: str,
    doc_scope: str = "",
    extra_entities: list[str] | None = None,
) -> ContextualizedChunk:
    """Build a concise situational context header from document metadata and entities."""
    entities = extract_entities(doc_title, section_path, raw_text, extra_scope=doc_scope)
    if extra_entities:
        seen = {e.lower() for e in entities}
        for ent in extra_entities:
            clean = ent.strip()
            if clean and clean.lower() not in seen:
                seen.add(clean.lower())
                entities.append(clean)
        entities = entities[:10]

    parts = [f"Document: {doc_title.strip()}", f"Section: {section_path.strip() or doc_title.strip()}"]
    if entities:
        parts.append(f"Entities: {', '.join(entities)}")
    scope = doc_scope.strip()
    if scope:
        trimmed = scope if len(scope) <= 140 else scope[:137].rstrip() + "..."
        parts.append(f"Scope: {trimmed}")

    prefix = "[" + " | ".join(parts) + "]"
    enriched = f"{prefix}\n{raw_text.strip()}"
    return ContextualizedChunk(
        context_prefix=prefix,
        enriched_text=enriched,
        entities=entities,
        mode="deterministic",
    )


async def build_contextual_prefix(
    doc_title: str,
    section_path: str,
    raw_text: str,
    doc_scope: str = "",
    settings: Settings | None = None,
    use_llm: bool = False,
) -> ContextualizedChunk:
    """Build situational context prefix with optional Gemini enrichment and deterministic fallback."""
    det = build_deterministic_prefix(doc_title, section_path, raw_text, doc_scope=doc_scope)
    if not use_llm or settings is None or not settings.gemini_api_key:
        reason = None
        if use_llm and (settings is None or not settings.gemini_api_key):
            reason = "GEMINI_API_KEY not configured; used deterministic contextualizer."
        return ContextualizedChunk(
            context_prefix=det.context_prefix,
            enriched_text=det.enriched_text,
            entities=det.entities,
            mode="deterministic",
            fallback_reason=reason,
        )

    prompt = (
        "Write one concise situational context sentence (max 35 words) locating the chunk below "
        "within its document so search retrieval resolves pronouns and acronyms. "
        'Respond strictly as JSON: {"prefix": "..."}.\n'
        f"Document: {doc_title}\n"
        f"Section: {section_path}\n"
        f"Document summary: {doc_scope[:400]}\n"
        f"Chunk: {raw_text[:800]}"
    )

    url = (
        f"https://generativelanguage.googleapis.com/v1beta/models/"
        f"{settings.gemini_model}:generateContent"
    )
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }

    try:
        async with httpx.AsyncClient(timeout=4.5) as client:
            resp = await client.post(
                url,
                headers={"x-goog-api-key": settings.gemini_api_key},
                json=payload,
            )
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            parsed = ContextualPrefixOutput.model_validate(json.loads(text))
            prefix = f"[Document: {doc_title} | Section: {section_path} | Context: {parsed.prefix.strip()}]"
            return ContextualizedChunk(
                context_prefix=prefix,
                enriched_text=f"{prefix}\n{raw_text.strip()}",
                entities=det.entities,
                mode="gemini",
            )
    except Exception:
        return ContextualizedChunk(
            context_prefix=det.context_prefix,
            enriched_text=det.enriched_text,
            entities=det.entities,
            mode="deterministic",
            fallback_reason="External contextualizer unavailable; used deterministic fallback.",
        )
