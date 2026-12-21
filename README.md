<p align="center">
  <img src="docs/images/logo.png?raw=true" alt="reranklab Lynx Logo" width="130" style="border-radius: 24px;" />
</p>

<h1 align="center">reranklab</h1>

<p align="center">
  <a href="https://reranklab.vercel.app"><img src="https://img.shields.io/badge/Live-reranklab.vercel.app-059669?style=flat-square" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/Python-3.12-1d4ed8?style=flat-square" alt="Python 3.12" />
  <img src="https://img.shields.io/badge/FastAPI-0.115+-047857?style=flat-square" alt="FastAPI" />
  <img src="https://img.shields.io/badge/PostgreSQL-pgvector%20%2B%20tsvector-334155?style=flat-square" alt="pgvector and tsvector" />
  <img src="https://img.shields.io/badge/Next.js-15-0f172a?style=flat-square" alt="Next.js 15" />
</p>

<p align="center">
  Contextual retrieval, hybrid Reciprocal Rank Fusion (RRF), and two-stage reranking benchmark workbench comparing four pipelines side by side with real IR metrics.
</p>

<p align="center">
  <img src="docs/images/reranklab_demo.gif" alt="reranklab live 4-pipeline retrieval and reranking benchmark demo" width="900" />
</p>

## What it does

`reranklab` runs four retrieval strategies side by side against the same document corpus and graded relevance judgments:

1. **Dense Vector**: cosine similarity over raw chunk embeddings (`vector(384)`).
2. **BM25 Lexical**: Okapi BM25 locally (`k1 = 1.5, b = 0.75`) or PostgreSQL `ts_rank_cd` with GIN indexes on Supabase.
3. **Hybrid RRF**: tunable weighted fusion `w_vec / (k_rrf + rank_vec) + w_lex / (k_rrf + rank_lex)`.
4. **Contextual + Rerank**: prepends document title, section path, extracted identifiers, and scope before embedding and indexing, fetches a top-`N` candidate pool via contextual RRF, then applies pairwise reranking to emit the top-`K` results.

Every query shows exact rank shifts (`+8`, `+20`, `Recovered`, `Missed`), graded relevance matches, weighted reranker feature breakdowns, `Recall@K`, `MRR`, `NDCG@K`, database and compute latency in milliseconds, and both raw and net contextual prompt token savings (accounting for contextual prefix token overhead).

## Screenshots

| 4-Pipeline Comparator (GDPR Art. 33, `+8` lift) | Tuning Sliders & Exact Identifier Query (`ERR_PG_4012`) |
| --- | --- |
| ![reranklab 4-pipeline comparator desktop](docs/images/reranklab_comparator_desktop.png) | ![reranklab tuning sliders and exact error code query](docs/images/reranklab_comparator_tuning.png) |

| Suite Ablation Benchmarks (`Recall@K`, `MRR`, `NDCG@K`) | Raw vs Contextualized Chunk Diff Inspector |
| --- | --- |
| ![reranklab suite ablation benchmarks](docs/images/reranklab_benchmarks.png) | ![reranklab corpus contextual diff inspector](docs/images/reranklab_corpus.png) |

<p align="center">
  <img src="docs/images/reranklab_mobile.png" alt="reranklab mobile viewport" width="280" />
</p>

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

- `/` : 4-column side-by-side pipeline comparator with unique eval query pills, failure-mode notes, custom free-text search, tuning sliders (`Top-K` 1 to 20, `Pool N` up to 40, `RRF k`, `w_vec`, `w_lex`, reranker mode), rank-lift indicators, net token overhead breakdown, and per-chunk weighted feature explanations. Supports `?collection=<id>&q=<text>` deep links.
- `/benchmarks` : suite-wide ablation runner across every evaluation query in a collection, dynamic `K` metric comparison chart (`Recall@1/3/K`, `MRR`, `NDCG@K`), median/p95 latency, raw and net contextual token efficiency, per-query drilldown with `recovered`/`missed` status, run history, and formula-safe CSV / JSON / printable A4 report export.
- `/corpus` : Markdown and plain-text document ingestion, raw vs contextual chunk diff inspection with prefix token counts, text/entity filtering, custom evaluation query registration with graded relevance (`1` partial, `2` exact), direct `Test` links into the comparator, and automatic cleanup of dangling evaluation queries when a custom document is deleted.

## Storage and fallback modes

- **Supabase Postgres (`pgvector` + `tsvector`)**: isolated `reranklab_*` tables with HNSW vector indexes (`embedding_raw`, `embedding_ctx`), GIN full-text indexes (`tsv_raw`, `tsv_ctx`), workspace-scoped RLS policies, and `SECURITY INVOKER` RPCs. See [docs/supabase_schema.sql](docs/supabase_schema.sql).
- **SQLite WAL (local offline default)**: zero-configuration local database at `.reranklab/reranklab.db` paired with pure-Python Okapi BM25 and deterministic 384-dim embeddings.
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
| `RERANKLAB_IP_SALT` | Salt for hashing client IPs in rate-limit buckets (random per process if empty) |
| `RERANKLAB_TRUST_PROXY` | Set `true` only behind a trusted reverse proxy that overwrites `X-Forwarded-For` |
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

## Brand identity

The logo uses a low-poly Eurasian Lynx inside a hexagonal frame because its tufted ears and sharp optics isolate buried signals from noisy candidate pools.

## Documentation

- [Architecture](docs/ARCHITECTURE.md)
- [Contextual retrieval and IR metrics math](docs/CONTEXTUAL_RETRIEVAL_MATH.md)
- [Supabase Postgres schema](docs/supabase_schema.sql)

## License

MIT. See [LICENSE](LICENSE).
