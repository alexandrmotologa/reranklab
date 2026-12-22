"""Pydantic v2 contracts for retrieval comparison, benchmarks, and corpus management."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, model_validator

from reranklab.config import (
    DEFAULT_CANDIDATE_POOL,
    DEFAULT_K_CUTOFF,
    DEFAULT_RRF_K,
    DEFAULT_W_LEX,
    DEFAULT_W_VEC,
    MAX_CANDIDATE_POOL,
    MAX_DOC_CHARS,
    MAX_K_CUTOFF,
    MAX_NOTES_CHARS,
    MAX_QUERY_CHARS,
    MAX_RRF_K,
    MAX_TITLE_CHARS,
    MAX_WEIGHT,
    MIN_CANDIDATE_POOL,
    MIN_K_CUTOFF,
    MIN_RRF_K,
    MIN_WEIGHT,
)

StrategyId = Literal["dense", "bm25", "hybrid_rrf", "contextual_rerank"]
RerankerMode = Literal["deterministic", "cohere", "gemini"]
RankStatus = Literal["improved", "dropped", "same", "recovered", "missed"]


class HealthResponse(BaseModel):
    status: str
    version: str
    storage_backend: str
    lexical_engine: str
    embedding_model: str
    available_rerankers: list[RerankerMode]
    contextual_llm_enabled: bool


class CollectionSummary(BaseModel):
    id: str
    name: str
    description: str
    domain: str
    is_seeded: bool
    chunk_count: int
    query_count: int


class ChunkItem(BaseModel):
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
    context_prefix_tokens: int = 0
    is_seeded: bool = False


class EvalQueryItem(BaseModel):
    id: str
    collection_id: str
    query_text: str
    failure_mode: str
    expected_chunk_ids: list[str]
    graded_relevance: dict[str, int]
    notes: str = ""
    is_seeded: bool = False


class RerankBreakdown(BaseModel):
    exact_id_match: float = 0.0
    has_query_identifiers: bool = False
    phrase_proximity: float = 0.0
    idf_coverage: float = 0.0
    section_alignment: float = 0.0
    contextual_dense: float = 0.0
    constraint_match: float = 0.0
    weighted_total: float = 0.0
    external_score: float | None = None
    external_omitted: bool = False
    matched_terms: list[str] = Field(default_factory=list)


class RankedChunkHit(BaseModel):
    chunk_id: str
    doc_id: str
    doc_title: str
    section_path: str
    raw_text: str
    context_prefix: str
    entities: list[str]
    token_count: int
    context_prefix_tokens: int = 0
    rank: int
    dense_rank: int | None = None
    bm25_rank: int | None = None
    rrf_rank: int | None = None
    delta_vs_dense: int | None = None
    score: float
    dense_score: float | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None
    relevance_grade: int | None = None
    rerank_breakdown: RerankBreakdown | None = None
    is_seeded: bool = True


class QueryMetrics(BaseModel):
    recall_at_1: float | None = None
    recall_at_3: float | None = None
    recall_at_5: float | None = None
    recall_at_k: float | None = None
    precision_at_k: float | None = None
    hit_at_k: float | None = None
    mrr: float | None = None
    ndcg_at_k: float | None = None
    ndcg_at_5: float | None = None
    first_relevant_rank: int | None = None
    tokens_total: int = 0


class StrategyResult(BaseModel):
    strategy: StrategyId
    label: str
    latency_ms: float
    candidate_count: int
    hits: list[RankedChunkHit]
    metrics: QueryMetrics


class CompareRequest(BaseModel):
    collection_id: str = Field(min_length=1, max_length=100)
    query_text: str = Field(min_length=1, max_length=MAX_QUERY_CHARS)
    eval_query_id: str | None = Field(default=None, max_length=100)
    k_cutoff: int = Field(default=DEFAULT_K_CUTOFF, ge=MIN_K_CUTOFF, le=MAX_K_CUTOFF)
    candidate_pool: int = Field(
        default=DEFAULT_CANDIDATE_POOL,
        ge=MIN_CANDIDATE_POOL,
        le=MAX_CANDIDATE_POOL,
    )
    rrf_k: int = Field(default=DEFAULT_RRF_K, ge=MIN_RRF_K, le=MAX_RRF_K)
    w_vec: float = Field(default=DEFAULT_W_VEC, ge=MIN_WEIGHT, le=MAX_WEIGHT)
    w_lex: float = Field(default=DEFAULT_W_LEX, ge=MIN_WEIGHT, le=MAX_WEIGHT)
    reranker_mode: RerankerMode = "deterministic"

    @model_validator(mode="after")
    def validate_weights_and_pool(self) -> CompareRequest:
        if self.w_vec == 0.0 and self.w_lex == 0.0:
            raise ValueError("At least one of w_vec or w_lex must be greater than zero.")
        if self.candidate_pool < self.k_cutoff:
            self.candidate_pool = self.k_cutoff
        if not self.query_text.strip():
            raise ValueError("query_text cannot be blank.")
        self.query_text = self.query_text.strip()
        return self


class TokenEfficiencySummary(BaseModel):
    pool_size: int
    top_k: int
    raw_pool_tokens: int
    reranked_topk_tokens: int
    context_prefix_topk_tokens: int = 0
    contextual_topk_tokens: int = 0
    saved_tokens: int
    savings_pct: float
    contextual_savings_pct: float = 0.0


class Stage1Diagnostic(BaseModel):
    missed_in_pool: list[str] = Field(default_factory=list)
    in_pool_below_k: list[str] = Field(default_factory=list)
    pool_ranks: dict[str, int] = Field(default_factory=dict)
    reranked_ranks: dict[str, int] = Field(default_factory=dict)


class CompareResponse(BaseModel):
    collection_id: str
    query_text: str
    eval_query_id: str | None
    eval_query_notes: str | None = None
    failure_mode: str | None
    has_ground_truth: bool
    expected_chunk_ids: list[str]
    graded_relevance: dict[str, int]
    k_cutoff: int
    candidate_pool: int
    rrf_k: int
    w_vec: float
    w_lex: float
    requested_reranker_mode: RerankerMode
    active_reranker_mode: RerankerMode
    reranker_fallback_reason: str | None = None
    storage_backend: str
    lexical_engine: str
    db_latency_ms: float = 0.0
    zero_lexical_match: bool
    token_efficiency: TokenEfficiencySummary
    stage1_diagnostic: Stage1Diagnostic = Field(default_factory=Stage1Diagnostic)
    strategies: dict[StrategyId, StrategyResult]


class SuiteRunRequest(BaseModel):
    collection_id: str = Field(min_length=1, max_length=100)
    k_cutoff: int = Field(default=DEFAULT_K_CUTOFF, ge=MIN_K_CUTOFF, le=MAX_K_CUTOFF)
    candidate_pool: int = Field(
        default=DEFAULT_CANDIDATE_POOL,
        ge=MIN_CANDIDATE_POOL,
        le=MAX_CANDIDATE_POOL,
    )
    rrf_k: int = Field(default=DEFAULT_RRF_K, ge=MIN_RRF_K, le=MAX_RRF_K)
    w_vec: float = Field(default=DEFAULT_W_VEC, ge=MIN_WEIGHT, le=MAX_WEIGHT)
    w_lex: float = Field(default=DEFAULT_W_LEX, ge=MIN_WEIGHT, le=MAX_WEIGHT)
    reranker_mode: RerankerMode = "deterministic"

    @model_validator(mode="after")
    def validate_weights_and_pool(self) -> SuiteRunRequest:
        if self.w_vec == 0.0 and self.w_lex == 0.0:
            raise ValueError("At least one of w_vec or w_lex must be greater than zero.")
        if self.candidate_pool < self.k_cutoff:
            self.candidate_pool = self.k_cutoff
        return self


class AggregateStrategyMetrics(BaseModel):
    strategy: StrategyId
    label: str
    recall_at_1: float
    recall_at_3: float
    recall_at_5: float
    recall_at_k: float
    mrr: float
    ndcg_at_5: float
    ndcg_at_k: float
    hit_at_k: float
    median_latency_ms: float
    p95_latency_ms: float
    avg_tokens_sent: float


class QueryAblationRow(BaseModel):
    query_id: str
    query_text: str
    failure_mode: str
    expected_count: int
    dense_first_rank: int | None
    bm25_first_rank: int | None
    rrf_first_rank: int | None
    ctx_rerank_first_rank: int | None
    rank_lift_vs_dense: int | None
    rank_status: RankStatus = "same"
    dense_ndcg_at_5: float
    bm25_ndcg_at_5: float
    rrf_ndcg_at_5: float
    ctx_rerank_ndcg_at_5: float
    dense_ndcg_at_k: float = 0.0
    ctx_rerank_ndcg_at_k: float = 0.0
    ctx_rerank_recall_at_k: float = 0.0
    ctx_rerank_mrr: float
    token_savings_pct: float
    contextual_savings_pct: float = 0.0


class BenchmarkSuiteResponse(BaseModel):
    run_id: str
    collection_id: str
    query_count: int
    k_cutoff: int
    candidate_pool: int
    rrf_k: int
    w_vec: float
    w_lex: float
    active_reranker_mode: RerankerMode
    storage_backend: str
    lexical_engine: str
    db_latency_ms: float = 0.0
    avg_token_savings_pct: float
    avg_contextual_savings_pct: float = 0.0
    aggregates: dict[StrategyId, AggregateStrategyMetrics]
    per_query: list[QueryAblationRow]


class SavedRunItem(BaseModel):
    id: str
    collection_id: str
    k_cutoff: int
    candidate_pool: int
    rrf_k: int
    w_vec: float
    w_lex: float
    reranker_mode: str
    query_count: int
    metrics_summary: dict[str, object]
    created_at: str


class IngestDocumentRequest(BaseModel):
    collection_id: str = Field(min_length=1, max_length=100)
    doc_title: str = Field(min_length=2, max_length=MAX_TITLE_CHARS)
    content: str = Field(min_length=20, max_length=MAX_DOC_CHARS)
    use_llm_context: bool = False


class IngestDocumentResponse(BaseModel):
    doc_id: str
    doc_title: str
    collection_id: str
    chunks_created: int
    contextualizer_mode: str
    fallback_reason: str | None = None
    chunks: list[ChunkItem]


class CreateEvalQueryRequest(BaseModel):
    collection_id: str = Field(min_length=1, max_length=100)
    query_text: str = Field(min_length=3, max_length=MAX_QUERY_CHARS)
    failure_mode: str = Field(default="custom", max_length=60)
    expected_chunk_ids: list[str] = Field(min_length=1, max_length=20)
    graded_relevance: dict[str, int] = Field(default_factory=dict)
    notes: str = Field(default="", max_length=MAX_NOTES_CHARS)

    @model_validator(mode="after")
    def normalize_ground_truth(self) -> CreateEvalQueryRequest:
        cleaned = list(dict.fromkeys(cid.strip() for cid in self.expected_chunk_ids if cid.strip()))
        if not cleaned:
            raise ValueError("expected_chunk_ids must contain at least one valid chunk ID.")
        self.expected_chunk_ids = cleaned
        normalized: dict[str, int] = {}
        for cid in cleaned:
            grade = int(self.graded_relevance.get(cid, 2))
            normalized[cid] = min(max(grade, 1), 2)
        self.graded_relevance = normalized
        self.query_text = self.query_text.strip()
        return self


class ContextualPrefixOutput(BaseModel):
    prefix: str = Field(min_length=10, max_length=360)


class ExternalRerankIndexScore(BaseModel):
    index: int = Field(ge=0)
    relevance_score: float = Field(ge=0.0, le=1.0)


class ExternalRerankOutput(BaseModel):
    results: list[ExternalRerankIndexScore]
