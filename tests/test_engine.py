"""Unit tests for BM25, embeddings, contextualizer, chunker, reranker, and IR metrics."""

from __future__ import annotations

import asyncio
import math

from reranklab.bm25 import BM25Index, extract_query_terms
from reranklab.chunker import split_document
from reranklab.config import Settings
from reranklab.contextualizer import build_contextual_prefix, build_deterministic_prefix
from reranklab.embeddings import cosine_similarity, embed_text
from reranklab.metrics import (
    compute_query_metrics,
    dcg_at_k,
    ndcg_at_k,
    percentile,
    recall_at_k,
    reciprocal_rank,
)
from reranklab.models import CompareRequest, EvalQueryItem, SuiteRunRequest
from reranklab.pipeline import ScoredChunkRow, execute_compare, execute_suite_benchmark
from reranklab.reranker import RerankCandidate, rerank_candidates
from reranklab.seed import SEED_COLLECTIONS, SEED_EVAL_QUERIES, build_seeded_chunks


def _dummy_settings() -> Settings:
    return Settings(
        env="test",
        storage_mode="sqlite",
        sqlite_path=":memory:",
        supabase_url="",
        supabase_anon_key="",
        cohere_api_key="",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        ip_salt="test-salt",
        allowed_origins=("http://localhost:3000",),
    )


def test_bm25_exact_identifier_and_zero_match() -> None:
    docs = [
        ("d1", "Check ERR_PG_4012 when PgBouncer idle sessions spike."),
        ("d2", "Routine TLS certificate rotation happens monthly."),
    ]
    idx = BM25Index.build(docs)
    scores = idx.score_all("ERR_PG_4012 pool")
    assert "d1" in scores
    assert "d2" not in scores
    assert scores["d1"] > 0.0

    # Stopwords-only and out-of-vocabulary queries return empty dict without crashing
    assert idx.score_all("the and for is it") == {}
    assert idx.score_all("nonexistent_zxq_token") == {}
    assert extract_query_terms("the and for") == []


def test_embeddings_dimension_and_normalization() -> None:
    v1 = embed_text("Acme Enterprise TIER-B latency SLA penalty cap 15% overage")
    v2 = embed_text("Enterprise latency SLA overage threshold and penalty cap")
    v3 = embed_text("GDPR supervisory breach notification within 72 hours")
    assert len(v1) == 384
    norm = math.sqrt(sum(x * x for x in v1))
    assert 0.99 <= norm <= 1.01
    assert cosine_similarity(v1, v2) > cosine_similarity(v1, v3)
    assert embed_text("") == [0.0] * 384


def test_ir_metrics_exact_math_and_zero_guards() -> None:
    graded = {"a": 2, "b": 1, "c": 0}
    ranked = ["c", "a", "x", "b"]
    rel_set = {"a", "b"}

    assert recall_at_k(ranked, rel_set, 1) == 0.0
    assert recall_at_k(ranked, rel_set, 2) == 0.5
    assert recall_at_k(ranked, rel_set, 4) == 1.0
    assert math.isclose(reciprocal_rank(ranked, rel_set), 0.5)

    expected_dcg = (2 / math.log2(3)) + (1 / math.log2(5))
    expected_idcg = (2 / math.log2(2)) + (1 / math.log2(3))
    assert math.isclose(dcg_at_k(ranked, graded, 5), expected_dcg, rel_tol=1e-6)
    assert math.isclose(ndcg_at_k(ranked, graded, 5), expected_dcg / expected_idcg, rel_tol=1e-6)

    # Zero-ground-truth guard
    assert ndcg_at_k(ranked, {}, 5) == 0.0
    assert recall_at_k(ranked, set(), 5) == 0.0
    qm = compute_query_metrics(ranked, {}, 5, tokens_total=120)
    assert qm.recall_at_k is None
    assert qm.tokens_total == 120

    assert percentile([1.0, 2.0, 3.0, 4.0], 50) == 2.5
    assert percentile([], 95) == 0.0


def test_chunker_preserves_markdown_hierarchy() -> None:
    md = (
        "# Billing Policy\n"
        "Intro overview paragraph.\n\n"
        "## SEPA Rules\n"
        "### Refund Window\n"
        "Unauthorized debits can be refunded within 13 months.\n\n"
        "## Tax\n"
        "Reverse charge applies with a valid German USt-IdNr.\n"
    )
    chunks = split_document("Billing Policy", md)
    assert len(chunks) == 3
    assert chunks[1].section_path == "Billing Policy > SEPA Rules > Refund Window"
    assert chunks[2].section_path == "Billing Policy > Tax"


def test_contextualizer_extracts_entities_and_falls_back() -> None:
    raw = "If that cap is exceeded, credits revert within 30d."
    ctx = build_deterministic_prefix(
        doc_title="Acme SLA v3.1",
        section_path="TIER-B Overage > Credits",
        raw_text=raw,
        doc_scope="Defines TIER-B overage penalty caps after Q2.",
    )
    assert "TIER-B" in ctx.entities
    assert "Q2" in ctx.entities
    assert ctx.context_prefix.startswith("[Document: Acme SLA v3.1")
    assert raw in ctx.enriched_text

    fallback = asyncio.run(
        build_contextual_prefix(
            doc_title="Acme SLA v3.1",
            section_path="TIER-B Overage",
            raw_text=raw,
            doc_scope="Defines TIER-B rules.",
            settings=_dummy_settings(),
            use_llm=True,
        )
    )
    assert fallback.mode == "deterministic"
    assert fallback.fallback_reason is not None


def test_reranker_fallback_without_external_keys() -> None:
    cand = RerankCandidate(
        chunk_id="c1",
        doc_title="PgBouncer Runbook",
        section_path="ERR_PG_4012 Exhaustion",
        context_prefix="[Document: PgBouncer Runbook | Section: ERR_PG_4012 Exhaustion]",
        raw_text="Terminate idle transactions older than 180 seconds.",
        enriched_text="[Document: PgBouncer Runbook | Section: ERR_PG_4012 Exhaustion]\nTerminate idle transactions older than 180 seconds.",
        entities=["ERR_PG_4012"],
        contextual_dense=0.55,
        contextual_rrf=0.03,
    )
    idx = BM25Index.build([(cand.chunk_id, cand.enriched_text)])
    res = asyncio.run(rerank_candidates("ERR_PG_4012 idle sessions", [cand], idx, "cohere", _dummy_settings()))
    assert res.active_mode == "deterministic"
    assert res.fallback_reason is not None
    assert res.scores["c1"] > 0.0
    assert res.breakdowns["c1"].exact_id_match == 1.0


def test_contextual_rerank_beats_dense_baseline_on_seeded_suites() -> None:
    seeded = build_seeded_chunks()
    settings = _dummy_settings()

    for col in SEED_COLLECTIONS:
        col_rows = [
            ScoredChunkRow(
                id=str(r["id"]),
                collection_id=str(r["collection_id"]),
                doc_id=str(r["doc_id"]),
                doc_title=str(r["doc_title"]),
                section_path=str(r["section_path"]),
                raw_text=str(r["raw_text"]),
                context_prefix=str(r["context_prefix"]),
                enriched_text=str(r["enriched_text"]),
                entities=list(r["entities"]),  # type: ignore[arg-type]
                token_count=int(r["token_count"]),  # type: ignore[arg-type]
                is_seeded=True,
                embedding_raw=list(r["embedding_raw"]),  # type: ignore[arg-type]
                embedding_ctx=list(r["embedding_ctx"]),  # type: ignore[arg-type]
            )
            for r in seeded
            if r["collection_id"] == col.id
        ]
        pairs = [
            (
                EvalQueryItem(
                    id=q.id,
                    collection_id=q.collection_id,
                    query_text=q.query_text,
                    failure_mode=q.failure_mode,
                    expected_chunk_ids=list(q.expected_chunk_ids),
                    graded_relevance=dict(q.graded_relevance),
                    notes=q.notes,
                    is_seeded=True,
                ),
                col_rows,
            )
            for q in SEED_EVAL_QUERIES
            if q.collection_id == col.id
        ]
        suite = asyncio.run(
            execute_suite_benchmark(
                query_rows_pairs=pairs,
                request=SuiteRunRequest(collection_id=col.id, k_cutoff=5, candidate_pool=15),
                settings=settings,
                storage_backend="sqlite_wal",
                lexical_engine="okapi_bm25",
            )
        )
        dense_agg = suite.aggregates["dense"]
        ctx_agg = suite.aggregates["contextual_rerank"]
        assert ctx_agg.mrr >= dense_agg.mrr
        assert ctx_agg.ndcg_at_5 >= dense_agg.ndcg_at_5
        assert suite.avg_token_savings_pct > 40.0


def test_compare_handles_zero_lexical_match_cleanly() -> None:
    seeded = build_seeded_chunks()
    rows = [
        ScoredChunkRow(
            id=str(r["id"]),
            collection_id=str(r["collection_id"]),
            doc_id=str(r["doc_id"]),
            doc_title=str(r["doc_title"]),
            section_path=str(r["section_path"]),
            raw_text=str(r["raw_text"]),
            context_prefix=str(r["context_prefix"]),
            enriched_text=str(r["enriched_text"]),
            entities=list(r["entities"]),  # type: ignore[arg-type]
            token_count=int(r["token_count"]),  # type: ignore[arg-type]
            is_seeded=True,
            embedding_raw=list(r["embedding_raw"]),  # type: ignore[arg-type]
            embedding_ctx=list(r["embedding_ctx"]),  # type: ignore[arg-type]
        )
        for r in seeded
        if r["collection_id"] == "cloud-sla-runbooks"
    ]
    res = asyncio.run(
        execute_compare(
            rows=rows,
            request=CompareRequest(collection_id="cloud-sla-runbooks", query_text="the and for"),
            settings=_dummy_settings(),
            storage_backend="sqlite_wal",
            lexical_engine="okapi_bm25",
        )
    )
    assert res.zero_lexical_match is True
    assert res.strategies["bm25"].hits == []
    assert len(res.strategies["dense"].hits) == 5
    assert len(res.strategies["contextual_rerank"].hits) == 5
