export type StrategyId = "dense" | "bm25" | "hybrid_rrf" | "contextual_rerank";
export type RerankerMode = "deterministic" | "cohere" | "gemini";
export type RankStatus = "improved" | "dropped" | "same" | "recovered" | "missed";

export const STRATEGY_ORDER: StrategyId[] = [
  "dense",
  "bm25",
  "hybrid_rrf",
  "contextual_rerank",
];

export interface HealthResponse {
  status: string;
  version: string;
  storage_backend: string;
  lexical_engine: string;
  embedding_model: string;
  available_rerankers: RerankerMode[];
  contextual_llm_enabled: boolean;
}

export interface CollectionSummary {
  id: string;
  name: string;
  description: string;
  domain: string;
  is_seeded: boolean;
  chunk_count: number;
  query_count: number;
}

export interface ChunkItem {
  id: string;
  collection_id: string;
  doc_id: string;
  doc_title: string;
  section_path: string;
  raw_text: string;
  context_prefix: string;
  enriched_text: string;
  entities: string[];
  token_count: number;
  context_prefix_tokens: number;
  is_seeded: boolean;
}

export interface EvalQueryItem {
  id: string;
  collection_id: string;
  query_text: string;
  failure_mode: string;
  expected_chunk_ids: string[];
  graded_relevance: Record<string, number>;
  notes: string;
  is_seeded: boolean;
}

export interface RerankBreakdown {
  exact_id_match: number;
  has_query_identifiers: boolean;
  phrase_proximity: number;
  idf_coverage: number;
  section_alignment: number;
  contextual_dense: number;
  constraint_match: number;
  weighted_total: number;
  external_score: number | null;
  external_omitted: boolean;
  matched_terms: string[];
}

export interface RankedChunkHit {
  chunk_id: string;
  doc_id: string;
  doc_title: string;
  section_path: string;
  raw_text: string;
  context_prefix: string;
  entities: string[];
  token_count: number;
  context_prefix_tokens: number;
  rank: number;
  dense_rank: number | null;
  bm25_rank: number | null;
  rrf_rank: number | null;
  delta_vs_dense: number | null;
  score: number;
  dense_score: number | null;
  bm25_score: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  relevance_grade: number | null;
  rerank_breakdown: RerankBreakdown | null;
  is_seeded: boolean;
}

export interface QueryMetrics {
  recall_at_1: number | null;
  recall_at_3: number | null;
  recall_at_5: number | null;
  recall_at_k: number | null;
  precision_at_k: number | null;
  hit_at_k: number | null;
  mrr: number | null;
  ndcg_at_k: number | null;
  ndcg_at_5: number | null;
  first_relevant_rank: number | null;
  tokens_total: number;
}

export interface StrategyResult {
  strategy: StrategyId;
  label: string;
  latency_ms: number;
  candidate_count: number;
  hits: RankedChunkHit[];
  metrics: QueryMetrics;
}

export interface TokenEfficiencySummary {
  pool_size: number;
  top_k: number;
  raw_pool_tokens: number;
  reranked_topk_tokens: number;
  context_prefix_topk_tokens: number;
  contextual_topk_tokens: number;
  saved_tokens: number;
  savings_pct: number;
  contextual_savings_pct: number;
}

export interface Stage1Diagnostic {
  missed_in_pool: string[];
  in_pool_below_k: string[];
  pool_ranks: Record<string, number>;
  reranked_ranks: Record<string, number>;
}

export interface CompareResponse {
  collection_id: string;
  query_text: string;
  eval_query_id: string | null;
  eval_query_notes: string | null;
  failure_mode: string | null;
  has_ground_truth: boolean;
  expected_chunk_ids: string[];
  graded_relevance: Record<string, number>;
  k_cutoff: number;
  candidate_pool: number;
  rrf_k: number;
  w_vec: number;
  w_lex: number;
  requested_reranker_mode: RerankerMode;
  active_reranker_mode: RerankerMode;
  reranker_fallback_reason: string | null;
  storage_backend: string;
  lexical_engine: string;
  db_latency_ms: number;
  zero_lexical_match: boolean;
  token_efficiency: TokenEfficiencySummary;
  stage1_diagnostic: Stage1Diagnostic;
  strategies: Record<StrategyId, StrategyResult>;
}

export interface AggregateStrategyMetrics {
  strategy: StrategyId;
  label: string;
  recall_at_1: number;
  recall_at_3: number;
  recall_at_5: number;
  recall_at_k: number;
  mrr: number;
  ndcg_at_5: number;
  ndcg_at_k: number;
  hit_at_k: number;
  median_latency_ms: number;
  p95_latency_ms: number;
  avg_tokens_sent: number;
}

export interface QueryAblationRow {
  query_id: string;
  query_text: string;
  failure_mode: string;
  expected_count: number;
  dense_first_rank: number | null;
  bm25_first_rank: number | null;
  rrf_first_rank: number | null;
  ctx_rerank_first_rank: number | null;
  rank_lift_vs_dense: number | null;
  rank_status: RankStatus;
  dense_ndcg_at_5: number;
  bm25_ndcg_at_5: number;
  rrf_ndcg_at_5: number;
  ctx_rerank_ndcg_at_5: number;
  dense_ndcg_at_k: number;
  ctx_rerank_ndcg_at_k: number;
  ctx_rerank_recall_at_k: number;
  ctx_rerank_mrr: number;
  token_savings_pct: number;
  contextual_savings_pct: number;
}

export interface BenchmarkSuiteResponse {
  run_id: string;
  collection_id: string;
  query_count: number;
  k_cutoff: number;
  candidate_pool: number;
  rrf_k: number;
  w_vec: number;
  w_lex: number;
  active_reranker_mode: RerankerMode;
  storage_backend: string;
  lexical_engine: string;
  db_latency_ms: number;
  avg_token_savings_pct: number;
  avg_contextual_savings_pct: number;
  aggregates: Record<StrategyId, AggregateStrategyMetrics>;
  per_query: QueryAblationRow[];
}

export interface SavedRunItem {
  id: string;
  collection_id: string;
  k_cutoff: number;
  candidate_pool: number;
  rrf_k: number;
  w_vec: number;
  w_lex: number;
  reranker_mode: string;
  query_count: number;
  metrics_summary: Record<string, unknown>;
  created_at: string;
}

export interface IngestDocumentResponse {
  doc_id: string;
  doc_title: string;
  collection_id: string;
  chunks_created: number;
  contextualizer_mode: string;
  fallback_reason: string | null;
  chunks: ChunkItem[];
}
