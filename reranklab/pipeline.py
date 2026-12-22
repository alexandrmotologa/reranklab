"""4-way retrieval and reranking comparator plus suite-wide ablation runner."""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass

from reranklab.bm25 import BM25Index, estimate_tokens
from reranklab.config import Settings
from reranklab.embeddings import cosine_similarity, embed_text
from reranklab.metrics import compute_query_metrics, percentile
from reranklab.models import (
    AggregateStrategyMetrics,
    BenchmarkSuiteResponse,
    CompareRequest,
    CompareResponse,
    EvalQueryItem,
    QueryAblationRow,
    RankedChunkHit,
    RankStatus,
    RerankerMode,
    Stage1Diagnostic,
    StrategyId,
    StrategyResult,
    SuiteRunRequest,
    TokenEfficiencySummary,
)
from reranklab.reranker import RerankCandidate, rerank_candidates

STRATEGY_LABELS: dict[StrategyId, str] = {
    "dense": "Dense Vector",
    "bm25": "BM25 Lexical",
    "hybrid_rrf": "Hybrid RRF",
    "contextual_rerank": "Contextual + Rerank",
}

STRATEGY_ORDER: tuple[StrategyId, ...] = (
    "dense",
    "bm25",
    "hybrid_rrf",
    "contextual_rerank",
)


@dataclass
class ScoredChunkRow:
    id: str
    collection_id: str
    doc_id: str
    doc_title: str
    section_path: str
    raw_text: str
    context_prefix: str
    enriched_text: str
    entities: list[str]
    token_count: int
    is_seeded: bool
    raw_dense_score: float = 0.0
    ctx_dense_score: float = 0.0
    raw_fts_score: float = 0.0
    ctx_fts_score: float = 0.0
    embedding_raw: list[float] | None = None
    embedding_ctx: list[float] | None = None


def _rrf_fuse(
    dense_ranks: dict[str, int],
    lex_ranks: dict[str, int],
    all_ids: list[str],
    tie_break: dict[str, float],
    rrf_k: int,
    w_vec: float,
    w_lex: float,
) -> list[tuple[str, float]]:
    scored: list[tuple[str, float]] = []
    for cid in all_ids:
        score = 0.0
        if cid in dense_ranks and w_vec > 0.0:
            score += w_vec / (rrf_k + dense_ranks[cid])
        if cid in lex_ranks and w_lex > 0.0:
            score += w_lex / (rrf_k + lex_ranks[cid])
        scored.append((cid, round(score, 6)))
    scored.sort(key=lambda pair: (-pair[1], -tie_break.get(pair[0], 0.0), pair[0]))
    return scored


def _classify_rank_status(dense_rank: int | None, ctx_rank: int | None) -> RankStatus:
    if dense_rank is None and ctx_rank is None:
        return "missed"
    if dense_rank is None and ctx_rank is not None:
        return "recovered"
    if dense_rank is not None and ctx_rank is None:
        return "dropped"
    assert dense_rank is not None and ctx_rank is not None
    if ctx_rank < dense_rank:
        return "improved"
    if ctx_rank > dense_rank:
        return "dropped"
    return "same"


async def execute_compare(
    rows: list[ScoredChunkRow],
    request: CompareRequest,
    settings: Settings,
    storage_backend: str,
    lexical_engine: str,
    eval_query: EvalQueryItem | None = None,
    db_latency_ms: float = 0.0,
) -> CompareResponse:
    """Execute Dense, BM25, Hybrid RRF, and Contextual + Rerank side by side."""
    by_id: dict[str, ScoredChunkRow] = {r.id: r for r in rows}
    prefix_tokens_by_id: dict[str, int] = {r.id: estimate_tokens(r.context_prefix) for r in rows}
    all_ids = list(by_id.keys())
    query_vec = embed_text(request.query_text)

    # Ensure dense scores exist for SQLite rows
    for row in rows:
        if row.embedding_raw is not None:
            row.raw_dense_score = cosine_similarity(query_vec, row.embedding_raw)
        if row.embedding_ctx is not None:
            row.ctx_dense_score = cosine_similarity(query_vec, row.embedding_ctx)

    use_pg_fts = lexical_engine == "pg_tsvector"

    # Skip building unused raw BM25 index when Postgres tsvector handles lexical scoring
    bm25_raw_index = None if use_pg_fts else BM25Index.build([(r.id, r.raw_text) for r in rows])
    bm25_ctx_index = BM25Index.build([(r.id, r.enriched_text) for r in rows])

    graded: dict[str, int] = dict(eval_query.graded_relevance) if eval_query else {}
    expected_ids: list[str] = list(eval_query.expected_chunk_ids) if eval_query else []
    has_gt = bool(expected_ids and any(v > 0 for v in graded.values()))

    # ---- Stage A: Dense Vector Only ----
    t0 = time.perf_counter()
    dense_sorted = sorted(
        ((r.id, round(r.raw_dense_score, 6)) for r in rows),
        key=lambda pair: (-pair[1], pair[0]),
    )
    dense_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    dense_rank_map = {cid: idx for idx, (cid, _) in enumerate(dense_sorted, start=1)}
    dense_score_map = dict(dense_sorted)

    # ---- Stage B: Lexical BM25 / ts_rank_cd ----
    t0 = time.perf_counter()
    if use_pg_fts or bm25_raw_index is None:
        raw_lex_scores = {r.id: round(r.raw_fts_score, 6) for r in rows if r.raw_fts_score > 0.0}
    else:
        raw_lex_scores = bm25_raw_index.score_all(request.query_text)
    bm25_sorted = sorted(
        raw_lex_scores.items(),
        key=lambda pair: (-pair[1], pair[0]),
    )
    bm25_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    bm25_rank_map = {cid: idx for idx, (cid, _) in enumerate(bm25_sorted, start=1)}
    bm25_score_map = dict(bm25_sorted)
    zero_lexical_match = len(bm25_sorted) == 0

    # ---- Stage C: Tunable Hybrid RRF ----
    t0 = time.perf_counter()
    rrf_sorted = _rrf_fuse(
        dense_ranks=dense_rank_map,
        lex_ranks=bm25_rank_map,
        all_ids=all_ids,
        tie_break=dense_score_map,
        rrf_k=request.rrf_k,
        w_vec=request.w_vec,
        w_lex=request.w_lex,
    )
    rrf_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    rrf_rank_map = {cid: idx for idx, (cid, _) in enumerate(rrf_sorted, start=1)}
    rrf_score_map = dict(rrf_sorted)

    # ---- Stage D: Contextual Retrieval + Two-Stage Reranker ----
    t0 = time.perf_counter()
    ctx_dense_sorted = sorted(
        ((r.id, round(r.ctx_dense_score, 6)) for r in rows),
        key=lambda pair: (-pair[1], pair[0]),
    )
    ctx_dense_rank_map = {cid: idx for idx, (cid, _) in enumerate(ctx_dense_sorted, start=1)}
    ctx_dense_score_map = dict(ctx_dense_sorted)

    if use_pg_fts:
        ctx_lex_scores = {r.id: round(r.ctx_fts_score, 6) for r in rows if r.ctx_fts_score > 0.0}
    else:
        ctx_lex_scores = bm25_ctx_index.score_all(request.query_text)
    ctx_lex_sorted = sorted(ctx_lex_scores.items(), key=lambda pair: (-pair[1], pair[0]))
    ctx_lex_rank_map = {cid: idx for idx, (cid, _) in enumerate(ctx_lex_sorted, start=1)}

    ctx_rrf_sorted = _rrf_fuse(
        dense_ranks=ctx_dense_rank_map,
        lex_ranks=ctx_lex_rank_map,
        all_ids=all_ids,
        tie_break=ctx_dense_score_map,
        rrf_k=request.rrf_k,
        w_vec=request.w_vec,
        w_lex=request.w_lex,
    )
    pool_limit = min(request.candidate_pool, len(ctx_rrf_sorted))
    pool_pairs = ctx_rrf_sorted[:pool_limit]
    pool_rrf_map = dict(pool_pairs)

    candidates = [
        RerankCandidate(
            chunk_id=cid,
            doc_title=by_id[cid].doc_title,
            section_path=by_id[cid].section_path,
            context_prefix=by_id[cid].context_prefix,
            raw_text=by_id[cid].raw_text,
            enriched_text=by_id[cid].enriched_text,
            entities=by_id[cid].entities,
            contextual_dense=ctx_dense_score_map.get(cid, 0.0),
            contextual_rrf=pool_rrf_map.get(cid, 0.0),
        )
        for cid, _ in pool_pairs
    ]

    rerank_res = await rerank_candidates(
        query=request.query_text,
        candidates=candidates,
        bm25_ctx=bm25_ctx_index,
        requested_mode=request.reranker_mode,
        settings=settings,
    )
    reranked_sorted = sorted(
        rerank_res.scores.items(),
        key=lambda pair: (-pair[1], -pool_rrf_map.get(pair[0], 0.0), pair[0]),
    )
    ctx_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    def _build_hits(
        ordered: list[tuple[str, float]],
        stage: StrategyId,
    ) -> tuple[list[RankedChunkHit], int]:
        shown = ordered[: request.k_cutoff]
        hits: list[RankedChunkHit] = []
        toks = 0
        for rank, (cid, score) in enumerate(shown, start=1):
            row = by_id[cid]
            toks += row.token_count
            d_rank = dense_rank_map.get(cid)
            delta = (d_rank - rank) if d_rank is not None else None
            rel_grade = graded.get(cid, 0) if has_gt else None
            hits.append(
                RankedChunkHit(
                    chunk_id=cid,
                    doc_id=row.doc_id,
                    doc_title=row.doc_title,
                    section_path=row.section_path,
                    raw_text=row.raw_text,
                    context_prefix=row.context_prefix,
                    entities=row.entities,
                    token_count=row.token_count,
                    context_prefix_tokens=prefix_tokens_by_id.get(cid, 0)
                    if stage == "contextual_rerank"
                    else 0,
                    rank=rank,
                    dense_rank=d_rank,
                    bm25_rank=bm25_rank_map.get(cid),
                    rrf_rank=rrf_rank_map.get(cid),
                    delta_vs_dense=delta,
                    score=round(score, 4),
                    dense_score=round(dense_score_map.get(cid, 0.0), 4),
                    bm25_score=round(bm25_score_map.get(cid, 0.0), 4)
                    if cid in bm25_score_map
                    else None,
                    rrf_score=round(rrf_score_map.get(cid, 0.0), 4),
                    rerank_score=round(rerank_res.scores[cid], 4)
                    if stage == "contextual_rerank"
                    else None,
                    relevance_grade=rel_grade,
                    rerank_breakdown=rerank_res.breakdowns.get(cid)
                    if stage == "contextual_rerank"
                    else None,
                    is_seeded=row.is_seeded,
                )
            )
        return hits, toks

    dense_hits, dense_toks = _build_hits(dense_sorted, "dense")
    bm25_hits, bm25_toks = _build_hits(bm25_sorted, "bm25")
    rrf_hits, rrf_toks = _build_hits(rrf_sorted, "hybrid_rrf")
    ctx_hits, ctx_toks = _build_hits(reranked_sorted, "contextual_rerank")

    dense_ids = [cid for cid, _ in dense_sorted]
    bm25_ids = [cid for cid, _ in bm25_sorted]
    rrf_ids = [cid for cid, _ in rrf_sorted]
    ctx_ids = [cid for cid, _ in reranked_sorted]
    ctx_pool_rank_map = {cid: idx for idx, (cid, _) in enumerate(ctx_rrf_sorted, start=1)}
    ctx_rerank_pos_map = {cid: idx for idx, (cid, _) in enumerate(reranked_sorted, start=1)}
    top_k_ctx_set = set(ctx_ids[: request.k_cutoff])
    missed_in_pool: list[str] = []
    in_pool_below_k: list[str] = []
    diag_pool_ranks: dict[str, int] = {}
    diag_reranked_ranks: dict[str, int] = {}
    if has_gt:
        for cid in expected_ids:
            if graded.get(cid, 0) <= 0:
                continue
            pool_rank = ctx_pool_rank_map.get(cid)
            if pool_rank is not None:
                diag_pool_ranks[cid] = pool_rank
            if cid in ctx_rerank_pos_map:
                diag_reranked_ranks[cid] = ctx_rerank_pos_map[cid]
            if cid not in top_k_ctx_set:
                if pool_rank is None or pool_rank > pool_limit:
                    missed_in_pool.append(cid)
                else:
                    in_pool_below_k.append(cid)

    strategies: dict[StrategyId, StrategyResult] = {
        "dense": StrategyResult(
            strategy="dense",
            label=STRATEGY_LABELS["dense"],
            latency_ms=dense_ms,
            candidate_count=len(dense_sorted),
            hits=dense_hits,
            metrics=compute_query_metrics(dense_ids, graded, request.k_cutoff, dense_toks),
        ),
        "bm25": StrategyResult(
            strategy="bm25",
            label=STRATEGY_LABELS["bm25"],
            latency_ms=bm25_ms,
            candidate_count=len(bm25_sorted),
            hits=bm25_hits,
            metrics=compute_query_metrics(bm25_ids, graded, request.k_cutoff, bm25_toks),
        ),
        "hybrid_rrf": StrategyResult(
            strategy="hybrid_rrf",
            label=STRATEGY_LABELS["hybrid_rrf"],
            latency_ms=rrf_ms,
            candidate_count=len(rrf_sorted),
            hits=rrf_hits,
            metrics=compute_query_metrics(rrf_ids, graded, request.k_cutoff, rrf_toks),
        ),
        "contextual_rerank": StrategyResult(
            strategy="contextual_rerank",
            label=STRATEGY_LABELS["contextual_rerank"],
            latency_ms=ctx_ms,
            candidate_count=len(reranked_sorted),
            hits=ctx_hits,
            metrics=compute_query_metrics(ctx_ids, graded, request.k_cutoff, ctx_toks),
        ),
    }

    raw_pool_tokens = sum(by_id[cid].token_count for cid, _ in pool_pairs)
    ctx_prefix_topk_tokens = sum(h.context_prefix_tokens for h in ctx_hits)
    ctx_total_topk_tokens = ctx_toks + ctx_prefix_topk_tokens
    saved_tokens = max(0, raw_pool_tokens - ctx_toks)
    savings_pct = (saved_tokens / raw_pool_tokens * 100.0) if raw_pool_tokens > 0 else 0.0
    ctx_saved_tokens = raw_pool_tokens - ctx_total_topk_tokens
    ctx_savings_pct = (ctx_saved_tokens / raw_pool_tokens * 100.0) if raw_pool_tokens > 0 else 0.0

    return CompareResponse(
        collection_id=request.collection_id,
        query_text=request.query_text,
        eval_query_id=eval_query.id if eval_query else None,
        eval_query_notes=eval_query.notes if (eval_query and eval_query.notes) else None,
        failure_mode=eval_query.failure_mode if eval_query else None,
        has_ground_truth=has_gt,
        expected_chunk_ids=expected_ids,
        graded_relevance=graded,
        k_cutoff=request.k_cutoff,
        candidate_pool=pool_limit,
        rrf_k=request.rrf_k,
        w_vec=request.w_vec,
        w_lex=request.w_lex,
        requested_reranker_mode=request.reranker_mode,
        active_reranker_mode=rerank_res.active_mode,
        reranker_fallback_reason=rerank_res.fallback_reason,
        storage_backend=storage_backend,
        lexical_engine=lexical_engine,
        db_latency_ms=round(db_latency_ms, 2),
        zero_lexical_match=zero_lexical_match,
        token_efficiency=TokenEfficiencySummary(
            pool_size=pool_limit,
            top_k=min(request.k_cutoff, len(reranked_sorted)),
            raw_pool_tokens=raw_pool_tokens,
            reranked_topk_tokens=ctx_toks,
            context_prefix_topk_tokens=ctx_prefix_topk_tokens,
            contextual_topk_tokens=ctx_total_topk_tokens,
            saved_tokens=saved_tokens,
            savings_pct=round(savings_pct, 1),
            contextual_savings_pct=round(ctx_savings_pct, 1),
        ),
        stage1_diagnostic=Stage1Diagnostic(
            missed_in_pool=missed_in_pool,
            in_pool_below_k=in_pool_below_k,
            pool_ranks=diag_pool_ranks,
            reranked_ranks=diag_reranked_ranks,
        ),
        strategies=strategies,
    )


async def execute_suite_benchmark(
    query_rows_pairs: list[tuple[EvalQueryItem, list[ScoredChunkRow]]],
    request: SuiteRunRequest,
    settings: Settings,
    storage_backend: str,
    lexical_engine: str,
    db_latency_ms: float = 0.0,
) -> BenchmarkSuiteResponse:
    """Run all evaluation queries in a collection across all 4 strategies and aggregate metrics."""
    per_strategy_recall_1: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_recall_3: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_recall_5: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_recall_k: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_mrr: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_ndcg_5: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_ndcg_k: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_hit_k: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_latency: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}
    per_strategy_tokens: dict[StrategyId, list[float]] = {s: [] for s in STRATEGY_ORDER}

    per_query: list[QueryAblationRow] = []
    savings_list: list[float] = []
    ctx_savings_list: list[float] = []
    active_mode: RerankerMode = "deterministic"

    for eval_q, rows in query_rows_pairs:
        cmp_req = CompareRequest(
            collection_id=request.collection_id,
            query_text=eval_q.query_text,
            eval_query_id=eval_q.id,
            k_cutoff=request.k_cutoff,
            candidate_pool=request.candidate_pool,
            rrf_k=request.rrf_k,
            w_vec=request.w_vec,
            w_lex=request.w_lex,
            reranker_mode=request.reranker_mode,
        )
        res = await execute_compare(
            rows=rows,
            request=cmp_req,
            settings=settings,
            storage_backend=storage_backend,
            lexical_engine=lexical_engine,
            eval_query=eval_q,
        )
        active_mode = res.active_reranker_mode
        savings_list.append(res.token_efficiency.savings_pct)
        ctx_savings_list.append(res.token_efficiency.contextual_savings_pct)

        for sid in STRATEGY_ORDER:
            s_res = res.strategies[sid]
            m = s_res.metrics
            per_strategy_recall_1[sid].append(m.recall_at_1 or 0.0)
            per_strategy_recall_3[sid].append(m.recall_at_3 or 0.0)
            per_strategy_recall_5[sid].append(m.recall_at_5 or 0.0)
            per_strategy_recall_k[sid].append(m.recall_at_k or 0.0)
            per_strategy_mrr[sid].append(m.mrr or 0.0)
            per_strategy_ndcg_5[sid].append(m.ndcg_at_5 or 0.0)
            per_strategy_ndcg_k[sid].append(m.ndcg_at_k or 0.0)
            per_strategy_hit_k[sid].append(m.hit_at_k or 0.0)
            per_strategy_latency[sid].append(s_res.latency_ms)
            per_strategy_tokens[sid].append(float(m.tokens_total))

        d_rank = res.strategies["dense"].metrics.first_relevant_rank
        b_rank = res.strategies["bm25"].metrics.first_relevant_rank
        r_rank = res.strategies["hybrid_rrf"].metrics.first_relevant_rank
        c_rank = res.strategies["contextual_rerank"].metrics.first_relevant_rank
        lift = (d_rank - c_rank) if (d_rank is not None and c_rank is not None) else None
        status = _classify_rank_status(d_rank, c_rank)

        per_query.append(
            QueryAblationRow(
                query_id=eval_q.id,
                query_text=eval_q.query_text,
                failure_mode=eval_q.failure_mode,
                expected_count=len(eval_q.expected_chunk_ids),
                dense_first_rank=d_rank,
                bm25_first_rank=b_rank,
                rrf_first_rank=r_rank,
                ctx_rerank_first_rank=c_rank,
                rank_lift_vs_dense=lift,
                rank_status=status,
                dense_ndcg_at_5=res.strategies["dense"].metrics.ndcg_at_5 or 0.0,
                bm25_ndcg_at_5=res.strategies["bm25"].metrics.ndcg_at_5 or 0.0,
                rrf_ndcg_at_5=res.strategies["hybrid_rrf"].metrics.ndcg_at_5 or 0.0,
                ctx_rerank_ndcg_at_5=res.strategies["contextual_rerank"].metrics.ndcg_at_5 or 0.0,
                dense_ndcg_at_k=res.strategies["dense"].metrics.ndcg_at_k or 0.0,
                ctx_rerank_ndcg_at_k=res.strategies["contextual_rerank"].metrics.ndcg_at_k or 0.0,
                ctx_rerank_recall_at_k=res.strategies["contextual_rerank"].metrics.recall_at_k or 0.0,
                ctx_rerank_mrr=res.strategies["contextual_rerank"].metrics.mrr or 0.0,
                token_savings_pct=res.token_efficiency.savings_pct,
                contextual_savings_pct=res.token_efficiency.contextual_savings_pct,
            )
        )

    def _mean(vals: list[float]) -> float:
        return round(sum(vals) / len(vals), 4) if vals else 0.0

    aggregates: dict[StrategyId, AggregateStrategyMetrics] = {}
    for sid in STRATEGY_ORDER:
        aggregates[sid] = AggregateStrategyMetrics(
            strategy=sid,
            label=STRATEGY_LABELS[sid],
            recall_at_1=_mean(per_strategy_recall_1[sid]),
            recall_at_3=_mean(per_strategy_recall_3[sid]),
            recall_at_5=_mean(per_strategy_recall_5[sid]),
            recall_at_k=_mean(per_strategy_recall_k[sid]),
            mrr=_mean(per_strategy_mrr[sid]),
            ndcg_at_5=_mean(per_strategy_ndcg_5[sid]),
            ndcg_at_k=_mean(per_strategy_ndcg_k[sid]),
            hit_at_k=_mean(per_strategy_hit_k[sid]),
            median_latency_ms=round(percentile(per_strategy_latency[sid], 50), 3),
            p95_latency_ms=round(percentile(per_strategy_latency[sid], 95), 3),
            avg_tokens_sent=round(_mean(per_strategy_tokens[sid]), 1),
        )

    avg_savings = round(sum(savings_list) / len(savings_list), 1) if savings_list else 0.0
    avg_ctx_savings = (
        round(sum(ctx_savings_list) / len(ctx_savings_list), 1) if ctx_savings_list else 0.0
    )

    return BenchmarkSuiteResponse(
        run_id=f"run_{uuid.uuid4().hex[:12]}",
        collection_id=request.collection_id,
        query_count=len(query_rows_pairs),
        k_cutoff=request.k_cutoff,
        candidate_pool=request.candidate_pool,
        rrf_k=request.rrf_k,
        w_vec=request.w_vec,
        w_lex=request.w_lex,
        active_reranker_mode=active_mode,
        storage_backend=storage_backend,
        lexical_engine=lexical_engine,
        db_latency_ms=round(db_latency_ms, 2),
        avg_token_savings_pct=avg_savings,
        avg_contextual_savings_pct=avg_ctx_savings,
        aggregates=aggregates,
        per_query=per_query,
    )
