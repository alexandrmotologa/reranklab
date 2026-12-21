# Contextual retrieval and IR metrics math

This document defines the exact scoring formulas and evaluation metrics implemented in `reranklab`.

## 1. Dense vector retrieval (Stage A)

Each chunk has two 384-dimensional, L2-normalized embedding vectors produced by the deterministic feature-hashing encoder `reranklab-det-384-v1`:

- `embedding_raw`: computed from `raw_text` only.
- `embedding_ctx`: computed from `enriched_text` (`context_prefix + "\n" + raw_text`).

The encoder blends four hashed feature projections into a fixed 384-dimension space:
1. Unigram token hashing with identifier normalization (preserving codes like `ERR_PG_4012`, `TIER-B`, `SEPA-DD-04`, percentages, and versions).
2. Character trigram hashing over word tokens to capture morphological stems and partial SKU overlap.
3. Word bigram hashing to capture local phrase semantics (`latency sla`, `overage cap`, `breach window`).
4. Lightweight domain concept expansion mapping synonymous technical phrases to shared latent buckets.

Dense similarity is cosine similarity:

```text
sim_dense(q, c) = dot(v_q, v_c) / (||v_q|| * ||v_c||)
```

Since vectors are L2-normalized during ingestion, this simplifies to `dot(v_q, v_c)` locally and `1 - (embedding <=> q_vec)` in `pgvector`.

## 2. Lexical BM25 retrieval (Stage B)

The local engine and SQLite fallback implement Okapi BM25 with standard parameters `k1 = 1.5` and `b = 0.75`:

```text
IDF(t) = ln((N - df(t) + 0.5) / (df(t) + 0.5) + 1)

BM25(q, d) = sum_{t in q} IDF(t) * (tf(t, d) * (k1 + 1)) / (tf(t, d) + k1 * (1 - b + b * |d| / avgdl))
```

where `N` is the number of chunks in the collection, `df(t)` is the number of chunks containing token `t`, `tf(t, d)` is the term frequency in chunk `d`, and `avgdl` is the mean token length across the collection. Queries containing only stop words or out-of-vocabulary tokens return an empty ranked list without division-by-zero errors.

On Supabase Postgres, lexical ranking uses `ts_rank_cd` over stored `tsvector` columns indexed with GIN (`tsv_raw` and `tsv_ctx`).

## 3. Weighted Reciprocal Rank Fusion (Stage C)

Hybrid RRF combines the 1-based dense rank `rank_vec(c)` and lexical rank `rank_lex(c)` using smoothing constant `k_rrf` (default `60`) and user-tunable weights `(w_vec, w_lex)`:

```text
Score_RRF(c) = w_vec * (1 / (k_rrf + rank_vec(c))) + w_lex * (1 / (k_rrf + rank_lex(c)))
```

If a chunk is absent from one candidate list, that list contributes `0.0` to the fused score. Candidates are sorted descending by `Score_RRF`, breaking ties deterministically by dense similarity and then chunk ID.

## 4. Contextual retrieval and pairwise reranking (Stage D)

Stage D runs in two steps.

First, contextual enrichment prepends a compact situational header to each chunk before embedding and lexical indexing:

```text
[Document: {doc_title} | Section: {section_path} | Entities: {entities} | Scope: {scope}]
{raw_text}
```

When `GEMINI_API_KEY` is configured and within rate limits, the enricher can ask Gemini to produce a concise contextual prefix validated with Pydantic. Otherwise, the deterministic enricher extracts document metadata, section breadcrumbs, uppercase/alphanumeric identifiers, percentages, versions, regulatory tags, and a short scope summary from the first meaningful sentence of the document.

Second, Contextual RRF retrieves the top `N` candidates (`candidate_pool`, default `20`, max `40`). The pairwise reranker scores each `(query, candidate)` pair and emits the top `K` chunks. In deterministic mode, the reranker computes a calibrated weighted sum of six normalized signals:

| Feature | Default weight | What it measures |
| --- | --- | --- |
| `exact_id_match` | `0.28` | Recall of exact codes, SKUs, error IDs, and alphanumeric identifiers (labeled `term recall` when the query contains no identifiers) |
| `phrase_proximity` | `0.20` | Query bigram hits and compact token span proximity inside the chunk |
| `idf_coverage` | `0.18` | IDF-weighted fraction of non-stopword query tokens present |
| `section_alignment` | `0.14` | Overlap between query terms and `[Document | Section | Entities]` header |
| `contextual_dense` | `0.12` | Cosine similarity between query and `embedding_ctx`, linearly mapped from `[-0.10, 0.75]` to `[0.0, 1.0]` via `clamp((sim + 0.10) / 0.85, 0, 1)` |
| `constraint_match` | `0.08` | Overlap of numbers, percentages, quarters, durations (`days`, `hours`, `minutes`, `seconds`, `weeks`, `months`, `years`), and status codes |

`weighted_total` strictly equals the sum of the six weighted feature terms. Equal rerank scores break ties deterministically using Stage-1 contextual RRF score and then chunk ID. Each result exposes both raw normalized component values and weighted contributions so rank movements (`delta_rank = rank_dense - rank_rerank`) remain auditable.

When `COHERE_API_KEY` or `GEMINI_API_KEY` is configured and the request opts into external reranking (`reranker_mode`), the engine sends the top `N` candidates to the provider, validates the returned ordering strictly with Pydantic, assigns `0.0` with `external_omitted = true` to any candidate omitted by the provider, and falls back to deterministic scoring on timeout or malformed output.

## 5. Evaluation metrics

Given ground-truth graded relevance map `R_q` (mapping chunk ID to `0`, `1`, or `2`) and binary relevant set `G_q = {c | R_q[c] > 0}`:

- **Recall@K:** `|Retrieved[:K] ∩ G_q| / |G_q|` (returns `0.0` if `G_q` is empty).
- **Precision@K:** `|Retrieved[:K] ∩ G_q| / K`.
- **Hit@K:** `1.0` if `|Retrieved[:K] ∩ G_q| > 0`, else `0.0`.
- **MRR (Mean Reciprocal Rank):** `1 / rank_first_relevant` across retrieved items up to `candidate_pool` (`0.0` if no relevant chunk appears).
- **NDCG@K (Normalized Discounted Cumulative Gain):**

```text
DCG@K = sum_{i=1..K} rel_i / log2(i + 1)
IDCG@K = sum_{i=1..min(K, |R_sorted|)} rel_sorted_i / log2(i + 1)
NDCG@K = 0.0 if IDCG@K == 0 else DCG@K / IDCG@K
```

- **Token savings:** Reports both raw reduction (sending `N` raw Stage-1 candidates vs `K` reranked raw chunks) and net contextual reduction (accounting for `context_prefix_tokens` on the `K` contextualized chunks):

```text
token_savings_pct = (tokens_raw_pool - tokens_reranked_topk) / tokens_raw_pool * 100
contextual_savings_pct = (tokens_raw_pool - (tokens_reranked_topk + tokens_prefix_topk)) / tokens_raw_pool * 100
```
