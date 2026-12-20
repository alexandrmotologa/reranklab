# reranklab

Contextual retrieval, hybrid Reciprocal Rank Fusion (RRF), and two-stage reranking benchmark workbench built with Python 3.12, FastAPI, PostgreSQL (`pgvector` + `tsvector`), and Next.js.

## What it does

`reranklab` runs four retrieval strategies side by side against the same document corpus and graded relevance judgments:

1. **Dense Vector**: cosine similarity over raw chunk embeddings (`vector(384)`).
2. **BM25 Lexical**: Okapi BM25 locally (`k1 = 1.5, b = 0.75`) or PostgreSQL `ts_rank_cd` with GIN indexes on Supabase.
3. **Hybrid RRF**: tunable weighted fusion `w_vec / (k_rrf + rank_vec) + w_lex / (k_rrf + rank_lex)`.
4. **Contextual + Rerank**: prepends document title, section path, extracted identifiers, and scope before embedding and indexing, fetches a top-`N` candidate pool via contextual RRF, then applies pairwise reranking to emit the top-`K` results.

Every query displays exact rank shifts (`#14 -> #1`), graded relevance matches, sub-score breakdowns, `Recall@K`, `MRR`, `NDCG@K`, stage latency in milliseconds, and prompt token savings between passing the full candidate pool and passing only the reranked top-`K` chunks.

## Ecosystem positioning

`reranklab` covers post-chunking retrieval fusion, contextual enrichment, and reranking evaluation without duplicating companion repositories:

| Repository | Primary scope | Boundary vs `reranklab` |
| --- | --- | --- |
| [chunkcraft](https://github.com/alexandrmotologa/chunkcraft) | Text splitting strategy benchmarks | Compares chunkers; does not evaluate RRF fusion or reranking |
| [hnswprobe](https://github.com/alexandrmotologa/hnswprobe) | HNSW graph degradation and tombstone diagnostics | Profiles ANN index health; does not run retrieval pipeline ablation |
| [ragdoctor](https://github.com/alexandrmotologa/ragdoctor) | Corpus knowledge-rot auditing | Detects contradictions and dead chunks; does not compute `NDCG@K` or `MRR` |
| [temporag](https://github.com/alexandrmotologa/temporag) | Bi-temporal versioned RAG (`daterange` + `pgvector`) | Handles valid-time filtering; does not benchmark contextual enrichment or reranking |
| [tenantrag](https://github.com/alexandrmotologa/tenantrag) | Multi-tenant Postgres RLS isolation | Verifies tenant leak prevention; does not compare reranking stages |
| [sqlrag](https://github.com/alexandrmotologa/sqlrag) | Dual-plane SQL and `pgvector` query router | Routes between relational SQL and docs; does not evaluate rerankers |
| [searchcraft](https://github.com/alexandrmotologa/searchcraft) | Lightweight embedded FTS5 hybrid search engine | Provides a compact command-palette binary; does not run IR ablation suites |
| [multihop](https://github.com/alexandrmotologa/multihop) | Agentic multi-hop GraphRAG engine | Traverses property graphs; does not score contextual prefix vs cross-feature reranking |
| [ragfuzz](https://github.com/alexandrmotologa/ragfuzz) | Adversarial RAG query fuzzer | Stress-tests robustness; does not benchmark 4-way retrieval fusion and reranking |
| [needlescope](https://github.com/alexandrmotologa/needlescope) | Long-context attention degradation profiler | Re-orders in-context salience; does not evaluate multi-stage retrieval pipelines |

## Routes

- `/` : 4-column side-by-side pipeline comparator with pre-seeded failure-mode queries, custom free-text search, hyperparameter sliders (`k_rrf`, `w_vec`, `w_lex`, `Top-K`, `Candidate Pool N`), rank-lift indicators, and per-chunk reranker feature breakdown.
- `/benchmarks` : suite-wide ablation runner across every evaluation query in a collection, metric comparison charts (`Recall@1/3/5`, `MRR`, `NDCG@5`), median/p95 latency, token efficiency, per-query failure drilldown, run history, and CSV / JSON / printable A4 report export.
- `/corpus` : Markdown and plain-text document ingestion, raw vs contextual chunk diff inspection, and custom evaluation query registration with graded ground-truth relevance (`1` partial, `2` exact).

## Storage and fallback modes

- **SQLite WAL (default local)**: zero-configuration local database at `.reranklab/reranklab.db` paired with pure-Python Okapi BM25 and deterministic 384-dim embeddings.
- **Supabase Postgres (`pgvector` + `tsvector`)**: isolated `reranklab_*` tables with HNSW vector indexes (`embedding_raw`, `embedding_ctx`), GIN full-text indexes (`tsv_raw`, `tsv_ctx`), workspace-scoped RLS policies, and `SECURITY INVOKER` RPCs. See [docs/supabase_schema.sql](docs/supabase_schema.sql).
- **Deterministic fallback**: when `COHERE_API_KEY` and `GEMINI_API_KEY` are empty or unavailable, contextual prefix extraction and pairwise reranking run deterministically in Python with no stubbed placeholders.

## Local setup

### Backend (Python 3.12)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
uvicorn reranklab.server:app --reload --port 8000
```

### Frontend (Next.js 15 + React 19)

```bash
npm install
npm run dev
```

Open `http://localhost:3000`. In local development, `next.config.ts` proxies `/api/*` requests to `http://127.0.0.1:8000`.

### Environment variables

Copy `.env.example` to `.env.local` (or export variables in your shell).

| Variable | Purpose |
| --- | --- |
| `RERANKLAB_STORAGE_MODE` | `sqlite` (default) or `supabase` |
| `RERANKLAB_SQLITE_PATH` | Path to local SQLite WAL database |
| `SUPABASE_URL` | Supabase project URL for `supabase` mode |
| `SUPABASE_ANON_KEY` | Publishable or anon key scoped by RLS |
| `COHERE_API_KEY` | Optional Cohere Rerank API key |
| `GEMINI_API_KEY` | Optional Gemini API key for LLM contextualization and reranking |
| `GEMINI_MODEL` | Gemini model ID (default `gemini-2.5-flash`) |
| `RERANKLAB_IP_SALT` | Salt for hashing client IPs in rate-limit buckets |
| `RERANKLAB_ALLOWED_ORIGINS` | Comma-separated CORS origins |

## Verification

```bash
.venv/bin/python -m pytest -q
.venv/bin/ruff check .
npm run typecheck
npm run lint
npm run build
```

On Windows, replace `.venv/bin/` with `.venv\Scripts\`.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Contextual retrieval and IR metrics math](docs/CONTEXTUAL_RETRIEVAL_MATH.md)
- [Supabase Postgres schema](docs/supabase_schema.sql)

## License

MIT. See [LICENSE](LICENSE).
