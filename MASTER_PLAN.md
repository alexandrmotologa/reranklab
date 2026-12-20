# `reranklab`: Architecture, Engineering and Vercel Deployment Master Plan

> Contextual Retrieval, Hybrid RRF Fusion, and Cross-Encoder Reranking Benchmark Workbench built with Python 3.12, FastAPI, PostgreSQL (`pgvector` + `tsvector`), and Next.js.
> Target Positioning: Applied AI Engineer, Search & RAG Systems Engineer, LLM Evaluation Developer.
> Ecosystem Synergy: Completes the end-to-end RAG engineering lifecycle by benchmarking post-chunking retrieval fusion, Anthropic-style Contextual Retrieval enrichment, and Top-K reranking alongside existing chunking and index diagnostics tools.

---

## 1. Executive Summary and Strategic Positioning

### 1.1 Real-World Engineering Problem
Even with clean text chunking and healthy vector indexes, naive RAG pipelines silently fail in production for three measurable reasons:
1. **Contextless Chunk Ambiguity:** A standalone chunk reading *"The threshold increases from 5% to 12% after Q2"* fails vector retrieval for *"Acme Enterprise SLA penalty cap"* because the document title, section path, and entity context were stripped during splitting.
2. **Exact-Token Blindness:** Pure cosine similarity misses SKU codes, error IDs (`ERR_PG_4012`), invoice references, or German/European regulatory identifiers where lexical BM25/`tsvector` dominates.
3. **Top-K Context Dilution vs Cost:** Sending 20 raw retrieved chunks straight into an LLM prompt inflates token latency and degrades answer accuracy ("lost in the middle"), whereas retrieving Top-25 candidates and applying a **Reranker** to pass only the sharpest Top-5 improves precision and lowers LLM spend.

### 1.2 Ecosystem Positioning Across Related Public Repositories (`0% Overlap`)

| Companion Project | Primary Responsibility | Clear Boundary vs `reranklab` |
| --- | --- | --- |
| [chunkcraft](https://github.com/alexandrmotologa/chunkcraft) | Pre-index text splitting strategies (fixed, recursive, semantic boundary) comparison | Evaluates how text is split; does not benchmark contextual enrichment, RRF fusion tuning, or cross-encoder reranking |
| [hnswprobe](https://github.com/alexandrmotologa/hnswprobe) | Index-level HNSW graph degradation and tombstone bloat diagnostics across vector DBs | Benchmarks ANN graph health and latency; does not run multi-stage retrieval and reranking ablation on queries |
| [ragdoctor](https://github.com/alexandrmotologa/ragdoctor) | Corpus-level knowledge-rot auditor finding cross-document contradictions and dead chunks | Audits static document staleness; does not score retrieval fusion vs reranker `NDCG@K` or `MRR` |
| [temporag](https://github.com/alexandrmotologa/temporag) | Bi-temporal `daterange` + `pgvector` valid-time query retrieval | Handles time-travel validity filtering; does not benchmark contextual retrieval and reranking |
| [tenantrag](https://github.com/alexandrmotologa/tenantrag) | Multi-tenant Postgres RLS pre-filtering vs post-filtering leak prevention | Enforces tenant security boundaries; does not compare Dense vs BM25 vs RRF vs Contextual+Rerank |
| [sqlrag](https://github.com/alexandrmotologa/sqlrag) | Dual-plane AST-verified SQL + `pgvector` query router | Routes between structured SQL tables and docs; does not run retrieval-reranking ablation |
| [searchcraft](https://github.com/alexandrmotologa/searchcraft) | Lightweight embedded FTS5 hybrid search engine with command palette widget | Ships a compact search binary; does not provide contextual enrichment or IR benchmark suites |
| [multihop](https://github.com/alexandrmotologa/multihop) | Agentic multi-hop GraphRAG engine with property graph traversal | Resolves multi-hop entity graphs; does not score contextual prefix vs cross-feature reranking |
| [ragfuzz](https://github.com/alexandrmotologa/ragfuzz) | Adversarial query fuzzer and semantic stress-testing engine | Fuzzes query robustness; does not run 4-way pipeline ablation |
| [needlescope](https://github.com/alexandrmotologa/needlescope) | Long-context attention degradation profiler and salience re-arranger | Optimizes in-context ordering; does not evaluate multi-stage retrieval and reranking |
| `reranklab` (this project) | 4-way Retrieval and Reranking Benchmark Studio comparing Dense Vector, Sparse BM25 (`tsvector`), RRF Hybrid, and Contextual Retrieval + Rerank with live `Recall@K`, `MRR`, `NDCG@K`, rank-shift view, and latency/cost modeling | Dedicated contextual retrieval and rerank workbench |

### 1.3 Portfolio and GitHub Positioning
- **GitHub Metadata Coupling (13 Topics across 4 Dimensions):**
  - *Primary Domain*: `contextual-retrieval`, `rag-evaluation`, `hybrid-search`, `reranking`
  - *Protocols / Formats*: `pgvector`, `postgresql`, `bm25`, `reciprocal-rank-fusion`
  - *Engineering Patterns*: `information-retrieval`, `ablation-benchmark`, `cross-encoder`
  - *Stack / Category*: `python`, `fastapi`, `nextjs`
- **90-Second Demo Hook:** Pick a seeded technical/SaaS corpus (or upload your own Markdown/PDF-extracted docs + relevance queries), run a 4-way ablation benchmark on a query containing exact IDs + implicit context (e.g. *"What happens to `TIER-B` latency SLA if monthly overage hits 15%?"*), inspect the **4-Column Pipeline Comparison** showing exact rank jumps (`#14 -> #1` after Contextual Enrichment + Reranking), and compare live `Recall@5`, `MRR`, `NDCG@5`, and LLM token savings.

---

## 2. System Architecture

```text
+-----------------------------------------------------------------------+
|     Next.js Scientific Retrieval Benchmark Console (src/app/)         |
|  4-Column Strategy Comparator + Rank-Shift Visualizer + Metric Cards  |
+-----------------------------------------------------------------------+
                                   |
                         REST JSON (/api/*)
                                   v
+-----------------------------------------------------------------------+
|        Python 3.12 FastAPI Retrieval & Rerank Engine (reranklab/)     |
|                                                                       |
|  +----------------------------------+   +--------------------------+  |
|  | Contextual Enricher Pipeline     |   | Evaluation Metrics Engine|  |
|  | - Prepends Doc Header, Section   |   | - Recall@K (K=1,3,5,10)  |  |
|  |   Breadcrumb & Entity Summary    |   | - MRR (Mean Recip. Rank) |  |
|  | - Deterministic + optional LLM   |   | - NDCG@K & Latency ms    |  |
|  +----------------------------------+   +--------------------------+  |
|                  |                                    ^               |
|                  v                                    |               |
|  +-----------------------------------------------------------------+  |
|  |               4-Pipeline Execution Comparator                   |  |
|  |  [1] Dense Vector (pgvector Cosine)                             |  |
|  |  [2] Lexical BM25 (PostgreSQL tsvector / Okapi BM25)            |  |
|  |  [3] Hybrid RRF (1/(k+r_vec) + 1/(k+r_bm25) w/ tunable weight)  |  |
|  |  [4] Contextual + Cross-Encoder Rerank (Top-20 -> Top-5)        |  |
|  +-----------------------------------------------------------------+  |
+-------------------------------------|---------------------------------+
                                      |
                                      v
+-----------------------------------------------------------------------+
|   Supabase Postgres (reranklab_* w/ pgvector HNSW & tsvector GIN)     |
|   + SQLite WAL + Pure-Python Okapi BM25 fallback when offline         |
+-----------------------------------------------------------------------+
```

---

## 3. Mathematical, Algorithmic and Storage Specifications

### 3.1 The 4 Compared Retrieval Stages
Given corpus chunks $C = \{c_1, \dots, c_M\}$ and a benchmark query $q$ with ground-truth relevant chunk IDs $G_q \subset C$:
1. **Stage A (Dense Vector Only):** Cosine similarity `1 - (embedding_raw <=> q_vec)` over raw chunk text `vector(384)`.
2. **Stage B (Lexical BM25 / `tsvector`):** Exact PostgreSQL `ts_rank_cd` (on Supabase Postgres) or Okapi BM25 ($k_1 = 1.5, b = 0.75$) locally on raw chunk tokens.
3. **Stage C (Tunable Hybrid RRF):**
   `Score_RRF(c) = w_vec * (1 / (k_rrf + rank_vec(c))) + w_lex * (1 / (k_rrf + rank_lex(c)))`
   with default `k_rrf = 60`, tunable weights `(w_vec, w_lex)` via UI sliders.
4. **Stage D (Contextual Retrieval + Two-Stage Reranker):**
   - *Contextual Enrichment:* Prepends situational context (`[Document: Title | Section: Hierarchy | Entities: Key Terms]`) before embedding (`embedding_ctx`) and indexing (`tsv_ctx`), eliminating pronoun/acronym orphan chunks.
   - *Stage 1 Recall Fetch:* Retrieves Top-`N` (`N = 20`) candidates via Contextual RRF.
   - *Stage 2 Cross-Encoder / Lexical-Semantic Joint Reranker:* Scores each `(query, candidate)` pair using joint token-proximity, entity-exact-match, section-alignment, and contextual dense score (plus optional external Cohere/Gemini rerank scoring when API keys are configured) to emit a precision-ordered Top-`K` (`K = 3` or `5`) list with rank-delta tracking (`delta_rank = rank_dense - rank_reranked`).

### 3.2 Real IR Metrics Computed Server-Side
Across every query or full benchmark suite (`eval_queries`):
- **Recall@K:** `|Retrieved[:K] ∩ G_q| / |G_q|`
- **Mean Reciprocal Rank (MRR):** `1 / rank_first_relevant` (0 if none in Top-`N`)
- **Normalized Discounted Cumulative Gain (NDCG@K):**
  `DCG@K = sum_{i=1..K} rel_i / log2(i + 1)`, divided by `IDCG@K` supporting graded relevance (`0 = irrelevant`, `1 = partial`, `2 = exact ground truth`).
- **Context Token Efficiency:** Exact token count passed to LLM in Top-20 raw vs Top-5 reranked (`~75%` prompt reduction quantified dynamically).

### 3.3 Storage Schema (`reranklab_*` & SQLite Fallback)
- `reranklab_collections` (`id`, `workspace_id`, `name`, `description`, `created_at`)
- `reranklab_chunks` (`id`, `collection_id`, `doc_title`, `section_path`, `raw_text`, `context_prefix`, `enriched_text`, `embedding_raw vector(384)`, `embedding_ctx vector(384)`, `tsv_raw tsvector`, `tsv_ctx tsvector`, `token_count`)
- `reranklab_eval_queries` (`id`, `collection_id`, `query_text`, `expected_chunk_ids jsonb`, `graded_relevance jsonb`, `notes`)
- `reranklab_runs` (`id`, `collection_id`, `k_cutoff`, `rrf_k`, `w_vec`, `w_lex`, `metrics_summary jsonb`, `created_at`)
- `reranklab_rate_limits` + RPC `reranklab_consume_rate_limit` protecting optional LLM contextualization / rerank calls.

### 3.4 Edge Cases & Security Guardrails
1. **Zero-Match Lexical Query:** Queries with only stop-words or out-of-vocabulary tokens return clean empty BM25 ranks without `DivisionByZero` in RRF or NDCG.
2. **Duplicate / Empty Ground Truth:** Queries without valid `expected_chunk_ids` return `422` when registering evaluation queries; DCG guards `IDCG == 0 -> 0.0`.
3. **Upload & Payload Bounds:** Uploaded corpus text capped at `2 MB` / `30,000` chars per batch (`max 150 chunks` per workspace), query strings capped at `500` chars, `k_cutoff` bounded `[1, 20]`, `candidate_pool` bounded `[k_cutoff, 40]`, `k_rrf` bounded `[1, 200]`, weights bounded `[0.0, 2.0]`.
4. **Workspace Isolation & Rate Limiting:** `X-Workspace-Id` is strictly validated against `^[a-zA-Z0-9_-]{8,64}$`; seeded collections are public-read while user uploads, custom queries, and saved runs stay isolated by `workspace_id`. Optional external rerank/contextualize calls are rate-limited with salted SHA-256 IP buckets.
5. **External Reranker & Contextualizer Resilience:** When `COHERE_API_KEY` or `GEMINI_API_KEY` is missing, times out, hits rate limits, or returns malformed JSON that fails Pydantic validation, execution falls back automatically to deterministic Python scoring and reports the active mode.
6. **Zero-Weight RRF Guard:** When both `w_vec == 0` and `w_lex == 0`, the API rejects the request with `422` instead of returning arbitrary ties.
7. **Deterministic Tie-Breaking:** Equal scores always break deterministically by secondary score and then `chunk_id`, ensuring identical metric output across repeated runs.
8. **HTML/XSS Safety:** All document excerpts and context prefixes are rendered safely as plain React text nodes with deterministic highlight offsets (no `dangerouslySetInnerHTML`).
9. **Deterministic Parity:** When no external LLM/Reranker API key is set, contextual prefix extraction and pair-wise cross-feature reranking execute 100% deterministically in Python with zero fake placeholders.

---

## 4. Core Workflows and UI Routes

1. **`/` (4-Column Retrieval & Reranking Playground):**
   - Query selector (pre-seeded hard queries showing failure modes + custom free-text query) + tunable sliders (`k_rrf`, `w_vec / w_lex`, `Top-K`, `Candidate Pool N`).
   - **4-Column Side-by-Side Comparison Grid** (`Dense Vector` | `BM25 Lexical` | `Hybrid RRF` | `Contextual + Rerank`), displaying rank badge (`#1`), rank delta badge (`+9` green lift), relevant ground-truth highlight, cosine/BM25/RRF/rerank sub-scores, and token cost comparison.
2. **`/benchmarks` (Suite-Wide Ablation Matrix & Recall/NDCG Charts):**
   - Run all queries in a collection simultaneously across all 4 strategies.
   - Displays `Recall@1/3/5`, `MRR`, `NDCG@5`, median latency (ms), and per-query failure drilldown + CSV / JSON / A4 Benchmark Report export.
3. **`/corpus` (Document Ingestion & Contextual Enrichment Inspector):**
   - Paste or upload Markdown/TXT documents + define expected ground-truth answers for custom queries; inspect raw chunk vs Contextual Enriched chunk side-by-side (`[Doc | Section | Entities] + Raw Chunk`).

---

## 5. UX, Visual Design Identity and Technical Stack

### 5.1 Distinct Visual Identity (Scientific Retrieval Benchmark Bench)
- **Genre & Palette:** *Precision Scientific Light UI* on Nordic Alabaster (`#F8FAFC`), Pure Panel White (`#FFFFFF`), Crisp Divider (`#E2E8F0`), Deep Navy Ink (`#0F172A`), Secondary Slate (`#475569`), Cobalt Primary (`#1D4ED8`), Rank Lift Emerald (`#059669`), Rank Drop Coral (`#DC2626`), Contextual Prefix Violet (`#7C3AED`).
- **Typography:** `Plus Jakarta Sans` for headings and strategy headers, `Inter` for body UI, `JetBrains Mono` (`tabular-nums`) for `Recall@K`, `MRR`, `NDCG`, rank deltas, and RRF formulas.
- **Anti-Slop Floor:** No gradient headings, no decorative badges or AI buzzwords, `white-space: nowrap; flex-shrink: 0` on all controls/tabs/pills, crisp hairline borders, `>= 4.5:1` WCAG contrast.
- **Distinct Home (`/`) Layout:** Signature **4-Column Side-by-Side Pipeline Comparator** with live rank-delta lift indicators.

### 5.2 Stack & Vercel Deployment
- **Frontend:** Next.js 15+ (App Router), React 19, TypeScript, Tailwind CSS (`src/`).
- **Backend:** Python 3.12 FastAPI + Pydantic v2 + Supabase Postgres (`pgvector` + `tsvector`) + SQLite WAL fallback (`reranklab/`, `api/index.py`).
- **Vercel Hybrid Routing:** `vercel.json` + `next.config.ts` dev rewrite.
- **Localization:** English-only clean technical copy with zero raw internal identifiers shown in UI.

---

## 6. Directory Structure

```text
reranklab/
├── api/
│   └── index.py                             # Vercel Python FastAPI ASGI entrypoint
├── reranklab/
│   ├── __init__.py
│   ├── config.py                            # Bounds, default hyperparameters, env config
│   ├── embeddings.py                        # Deterministic 384-dim semantic + domain embeddings
│   ├── contextualizer.py                    # Document/section/entity contextual prefix builder (det. + optional LLM)
│   ├── bm25.py                              # Pure-Python Okapi BM25 + tokenizer for local parity
│   ├── reranker.py                          # Pairwise joint-feature reranker + optional external API
│   ├── metrics.py                           # Recall@K, MRR, NDCG@K, token efficiency math
│   ├── pipeline.py                          # 4-strategy parallel runner + rank-delta calculator
│   ├── storage.py                           # Supabase Postgres (pgvector HNSW + tsvector GIN) + SQLite WAL
│   ├── seed.py                              # Realistic multi-domain benchmark collections & queries
│   └── server.py                            # FastAPI REST endpoints
├── src/
│   ├── app/                                 # /, /benchmarks, /corpus + globals.css + layout.tsx
│   ├── components/                          # FourWayComparator, RankLiftBadge, MetricBarChart, NavBar
│   └── lib/                                 # Typed API client, CSV/A4 export utilities
├── docs/
│   ├── ARCHITECTURE.md
│   ├── CONTEXTUAL_RETRIEVAL_MATH.md
│   ├── supabase_schema.sql
│   └── images/
├── tests/                                   # pytest suite (BM25, RRF, metrics, contextualizer, API)
├── pyproject.toml
├── requirements.txt
├── package.json
├── next.config.ts
├── vercel.json
├── .env.example
├── LICENSE
├── README.md
└── MASTER_PLAN.md
```

---

## 7. Implementation and Verification Roadmap

1. **Phase 1: Ecosystem Audit, Docs & Public GitHub Repo**
   - Initialize public GitHub repo (`About` + 12-14 topics), add `LICENSE`, `.env.example`, `docs/`, and initial `README.md`.
2. **Phase 2: Supabase `pgvector + tsvector` Schema**
   - Create `reranklab_*` tables (`embedding_raw`, `embedding_ctx`, `tsv_raw`, `tsv_ctx`, HNSW + GIN indexes, RLS, rate-limit RPC) + SQLite parity.
3. **Phase 3: Python IR & Reranking Engine (`reranklab/`, `api/`, `tests/`)**
   - Implement contextualizer, BM25, RRF fusion, reranker, IR metrics (`Recall@K`, `MRR`, `NDCG@K`), storage layer, and complete `pytest` + `ruff` verification.
4. **Phase 4: Next.js Scientific Benchmark UI (`src/`)**
   - Build `/`, `/benchmarks`, `/corpus` with 4-way pipeline comparison, interactive hyperparameter sliders, contextual diff preview, and CSV/A4 report export.
5. **Phase 5: Automated QA, Vercel Deployment & Responsive/A11y Gate**
   - Verify `pytest`, `ruff`, `tsc --noEmit`, `eslint .`, `next build`, deploy to Vercel, check live API + DB persistence, and run 6-viewport Playwright + accessibility checks.
6. **Phase 6 (Deferred to Final Stage): Branding & Portfolio Media**
   - Logo, live product screenshots, and demo GIF (`docs/images/reranklab_demo.gif`) are deferred to the final step.
