# Architecture

`reranklab` compares four retrieval and reranking pipelines side by side against the same corpus and ground-truth relevance judgments.

## Components

```text
+-------------------------------------------------------------------+
|  Next.js 15 App Router UI (src/)                                  |
|  - /           4-column pipeline comparator + rank-shift view     |
|  - /benchmarks Suite ablation matrix, charts, CSV/JSON/A4 export  |
|  - /corpus     Document ingestion, eval query editor, chunk diff  |
+-------------------------------------------------------------------+
                                |
                          REST JSON (/api/*)
                                v
+-------------------------------------------------------------------+
|  FastAPI Retrieval and Reranking Engine (reranklab/, api/)        |
|  - chunker.py        Markdown/TXT section-aware splitter          |
|  - contextualizer.py Situational header builder (det. + Gemini)   |
|  - embeddings.py     Deterministic 384-dim L2-normalized vectors  |
|  - bm25.py           Okapi BM25 with identifier tokenizer         |
|  - reranker.py       Pairwise cross-feature + Cohere/Gemini opt.  |
|  - metrics.py        Recall@K, MRR, NDCG@K, token efficiency      |
|  - pipeline.py       4-way comparator and suite ablation runner   |
|  - storage.py        Supabase PostgREST RPC + SQLite WAL parity   |
+-------------------------------------------------------------------+
                                |
                                v
+-------------------------------------------------------------------+
|  Persistence Layer                                                |
|  - Supabase Postgres: reranklab_* tables, pgvector HNSW, GIN FTS  |
|  - Local SQLite WAL: .reranklab/reranklab.db (offline fallback)   |
+-------------------------------------------------------------------+
```

## Request lifecycle

1. A client sends a workspace identifier in `X-Workspace-Id` (validated against `^[a-zA-Z0-9_-]{8,64}$`). Seeded collections are readable by all workspaces; uploaded documents, custom queries, and saved benchmark runs remain isolated per `workspace_id`.
2. On `POST /api/compare`, the engine retrieves the collection chunks (seeded plus workspace-owned) and runs all four strategies independently with `time.perf_counter()` timing:
   - `dense`: cosine distance over `embedding_raw`.
   - `bm25`: PostgreSQL `ts_rank_cd` (on Supabase) or Okapi BM25 (on SQLite) over raw chunk text.
   - `hybrid_rrf`: weighted Reciprocal Rank Fusion combining dense and lexical ranks.
   - `contextual_rerank`: contextual RRF over `embedding_ctx` and `tsv_ctx` fetching Top-`N` candidates (`candidate_pool`), followed by pairwise reranking to emit Top-`K`.
3. Every chunk returned in the comparator includes its rank delta relative to `dense` (`rank_dense - rank_strategy`), exact sub-scores, `context_prefix_tokens` overhead, graded relevance label when running a known evaluation query, and a structured weighted feature breakdown for the reranker stage.
4. `POST /api/benchmarks/run` executes the same comparator over every evaluation query in a collection, aggregates macro `Recall@1`, `Recall@3`, `Recall@5`, `Recall@K`, `MRR`, `NDCG@5`, `NDCG@K`, median latency, p95 latency, database latency, and raw-vs-contextualized prompt token counts, then persists a snapshot to `reranklab_runs`.
5. `DELETE /api/corpus/{collection_id}/{doc_id}` removes custom document chunks and prunes dangling references from custom evaluation queries (deleting any custom query left with zero expected chunks).

## Vercel hybrid routing

In local development, `next.config.ts` rewrites `/api/:path*` to `http://127.0.0.1:8000/api/:path*`. On Vercel, `vercel.json` routes `/api/:path*` to `api/index.py?__vercel_path=/api/:path*`, where a thin ASGI middleware restores the original request path before delegating to the FastAPI app.

## Security and fallback behavior

- Payload limits enforce 2 MB max upload size, 30,000 characters per ingested document, 150 custom chunks per workspace, and 500 characters per query.
- Numeric parameters are validated with Pydantic v2 bounds (`k_cutoff` in `[1, 20]`, `candidate_pool` in `[k_cutoff, 40]`, `rrf_k` in `[1, 200]`, weights in `[0.0, 2.0]`).
- When `COHERE_API_KEY` or `GEMINI_API_KEY` is absent, times out, or fails schema validation, the backend falls back to the deterministic local contextualizer and pairwise reranker and reports the active mode in the response payload.
- Optional external reranker/contextualizer calls check `reranklab_consume_rate_limit` using a salted SHA-256 hash of the client IP (consuming quota proportional to suite query count; `X-Forwarded-For` is trusted only when `RERANKLAB_TRUST_PROXY=true`).
- React renders document text and contextual headers exclusively as plain text nodes without `dangerouslySetInnerHTML`.

## Companion repositories

| Repository | Scope | Boundary vs `reranklab` |
| --- | --- | --- |
| [chunkcraft](https://github.com/alexandrmotologa/chunkcraft) | Text splitting strategies | Evaluates splitting algorithms, not post-chunking fusion or reranking |
| [hnswprobe](https://github.com/alexandrmotologa/hnswprobe) | HNSW graph health diagnostics | Profiles ANN recall decay and tombstones, not multi-stage query pipelines |
| [ragdoctor](https://github.com/alexandrmotologa/ragdoctor) | Corpus knowledge-rot auditing | Finds contradictions and dead chunks, not retrieval ranking metrics |
| [temporag](https://github.com/alexandrmotologa/temporag) | Bi-temporal versioned retrieval | Filters valid-time ranges, not contextual enrichment or reranking |
| [tenantrag](https://github.com/alexandrmotologa/tenantrag) | Multi-tenant RLS isolation | Verifies tenant leak prevention, not 4-way IR ablation |
| [sqlrag](https://github.com/alexandrmotologa/sqlrag) | SQL and vector query routing | Routes structured SQL vs docs, not reranker evaluation |
| [searchcraft](https://github.com/alexandrmotologa/searchcraft) | Embedded FTS5 hybrid search | Ships a compact command-palette engine, not a benchmark lab |
| [multihop](https://github.com/alexandrmotologa/multihop) | Multi-hop GraphRAG engine | Traverses property graphs, not contextual prefix + cross-feature reranking |
| [ragfuzz](https://github.com/alexandrmotologa/ragfuzz) | Adversarial RAG fuzzing | Generates stress-test queries, not side-by-side retrieval pipeline ablation |
| [needlescope](https://github.com/alexandrmotologa/needlescope) | Long-context attention profiling | Measures context-window salience, not multi-stage retrieval metrics |
