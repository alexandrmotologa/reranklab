-- reranklab isolated schema for Supabase Postgres
-- Uses SECURITY INVOKER functions and strict workspace-scoped RLS policies.
-- pgvector is expected in the extensions schema.

CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA extensions;

-- 1. Visitor workspace registry
CREATE TABLE IF NOT EXISTS public.reranklab_workspaces (
  id text PRIMARY KEY CHECK (id ~ '^[a-zA-Z0-9_-]{8,64}$'),
  created_at timestamptz NOT NULL DEFAULT now(),
  last_seen_at timestamptz NOT NULL DEFAULT now()
);

-- 2. Benchmark collections (seeded collections are public read; user collections are workspace-scoped)
CREATE TABLE IF NOT EXISTS public.reranklab_collections (
  id text PRIMARY KEY,
  workspace_id text,
  name text NOT NULL,
  description text NOT NULL,
  domain text NOT NULL DEFAULT 'general',
  is_seeded boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_reranklab_collections_ws
  ON public.reranklab_collections (workspace_id, is_seeded);

-- 3. Document chunks with both raw and contextualized vectors and tsvectors
CREATE TABLE IF NOT EXISTS public.reranklab_chunks (
  id text PRIMARY KEY,
  collection_id text NOT NULL REFERENCES public.reranklab_collections(id) ON DELETE CASCADE,
  workspace_id text,
  doc_id text NOT NULL,
  doc_title text NOT NULL,
  section_path text NOT NULL,
  raw_text text NOT NULL,
  context_prefix text NOT NULL,
  enriched_text text NOT NULL,
  entities text[] NOT NULL DEFAULT '{}',
  token_count integer NOT NULL DEFAULT 0 CHECK (token_count >= 0),
  embedding_raw extensions.vector(384) NOT NULL,
  embedding_ctx extensions.vector(384) NOT NULL,
  tsv_raw tsvector GENERATED ALWAYS AS (
    to_tsvector('english', coalesce(raw_text, '')) ||
    to_tsvector('simple', coalesce(raw_text, ''))
  ) STORED,
  tsv_ctx tsvector GENERATED ALWAYS AS (
    to_tsvector(
      'english',
      coalesce(doc_title, '') || ' ' ||
      coalesce(section_path, '') || ' ' ||
      coalesce(context_prefix, '') || ' ' ||
      coalesce(raw_text, '')
    ) ||
    to_tsvector(
      'simple',
      coalesce(doc_title, '') || ' ' ||
      coalesce(section_path, '') || ' ' ||
      coalesce(context_prefix, '') || ' ' ||
      coalesce(raw_text, '')
    )
  ) STORED,
  is_seeded boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_reranklab_chunks_collection
  ON public.reranklab_chunks (collection_id, workspace_id);

CREATE INDEX IF NOT EXISTS idx_reranklab_chunks_hnsw_raw
  ON public.reranklab_chunks
  USING hnsw (embedding_raw extensions.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_reranklab_chunks_hnsw_ctx
  ON public.reranklab_chunks
  USING hnsw (embedding_ctx extensions.vector_cosine_ops)
  WITH (m = 16, ef_construction = 64);

CREATE INDEX IF NOT EXISTS idx_reranklab_chunks_tsv_raw_gin
  ON public.reranklab_chunks
  USING gin (tsv_raw);

CREATE INDEX IF NOT EXISTS idx_reranklab_chunks_tsv_ctx_gin
  ON public.reranklab_chunks
  USING gin (tsv_ctx);

-- 4. Evaluation queries with graded relevance (0, 1, 2)
CREATE TABLE IF NOT EXISTS public.reranklab_eval_queries (
  id text PRIMARY KEY,
  collection_id text NOT NULL REFERENCES public.reranklab_collections(id) ON DELETE CASCADE,
  workspace_id text,
  query_text text NOT NULL,
  failure_mode text NOT NULL DEFAULT 'general',
  expected_chunk_ids jsonb NOT NULL DEFAULT '[]'::jsonb,
  graded_relevance jsonb NOT NULL DEFAULT '{}'::jsonb,
  notes text NOT NULL DEFAULT '',
  is_seeded boolean NOT NULL DEFAULT false,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_reranklab_queries_collection
  ON public.reranklab_eval_queries (collection_id, workspace_id);

-- 5. Persisted suite-wide ablation benchmark runs
CREATE TABLE IF NOT EXISTS public.reranklab_runs (
  id text PRIMARY KEY,
  collection_id text NOT NULL REFERENCES public.reranklab_collections(id) ON DELETE CASCADE,
  workspace_id text NOT NULL,
  k_cutoff integer NOT NULL CHECK (k_cutoff BETWEEN 1 AND 20),
  candidate_pool integer NOT NULL CHECK (candidate_pool BETWEEN 1 AND 40),
  rrf_k integer NOT NULL CHECK (rrf_k BETWEEN 1 AND 200),
  w_vec numeric(4, 2) NOT NULL,
  w_lex numeric(4, 2) NOT NULL,
  reranker_mode text NOT NULL DEFAULT 'deterministic',
  query_count integer NOT NULL DEFAULT 0,
  metrics_summary jsonb NOT NULL DEFAULT '{}'::jsonb,
  created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_reranklab_runs_ws_created
  ON public.reranklab_runs (workspace_id, created_at DESC);

-- 6. Atomic rate limiting buckets for optional LLM/reranker calls
CREATE TABLE IF NOT EXISTS public.reranklab_rate_limits (
  bucket_key text PRIMARY KEY,
  request_count integer NOT NULL DEFAULT 0,
  window_reset_at timestamptz NOT NULL,
  updated_at timestamptz NOT NULL DEFAULT now()
);

-- Enable Row-Level Security on every table
ALTER TABLE public.reranklab_workspaces ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reranklab_collections ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reranklab_chunks ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reranklab_eval_queries ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reranklab_runs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.reranklab_rate_limits ENABLE ROW LEVEL SECURITY;

-- Policies (workspace_id bound via app.workspace_id transaction setting)
DROP POLICY IF EXISTS reranklab_workspaces_self ON public.reranklab_workspaces;
CREATE POLICY reranklab_workspaces_self ON public.reranklab_workspaces
  FOR ALL TO anon, authenticated
  USING (id = nullif(current_setting('app.workspace_id', true), ''))
  WITH CHECK (id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_collections_read ON public.reranklab_collections;
CREATE POLICY reranklab_collections_read ON public.reranklab_collections
  FOR SELECT TO anon, authenticated
  USING (is_seeded = true OR workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_collections_write ON public.reranklab_collections;
CREATE POLICY reranklab_collections_write ON public.reranklab_collections
  FOR INSERT TO anon, authenticated
  WITH CHECK (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_chunks_read ON public.reranklab_chunks;
CREATE POLICY reranklab_chunks_read ON public.reranklab_chunks
  FOR SELECT TO anon, authenticated
  USING (is_seeded = true OR workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_chunks_insert ON public.reranklab_chunks;
CREATE POLICY reranklab_chunks_insert ON public.reranklab_chunks
  FOR INSERT TO anon, authenticated
  WITH CHECK (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_chunks_delete ON public.reranklab_chunks;
CREATE POLICY reranklab_chunks_delete ON public.reranklab_chunks
  FOR DELETE TO anon, authenticated
  USING (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_queries_read ON public.reranklab_eval_queries;
CREATE POLICY reranklab_queries_read ON public.reranklab_eval_queries
  FOR SELECT TO anon, authenticated
  USING (is_seeded = true OR workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_queries_insert ON public.reranklab_eval_queries;
CREATE POLICY reranklab_queries_insert ON public.reranklab_eval_queries
  FOR INSERT TO anon, authenticated
  WITH CHECK (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_queries_delete ON public.reranklab_eval_queries;
CREATE POLICY reranklab_queries_delete ON public.reranklab_eval_queries
  FOR DELETE TO anon, authenticated
  USING (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_queries_update ON public.reranklab_eval_queries;
CREATE POLICY reranklab_queries_update ON public.reranklab_eval_queries
  FOR UPDATE TO anon, authenticated
  USING (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''))
  WITH CHECK (is_seeded = false AND workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_runs_all ON public.reranklab_runs;
CREATE POLICY reranklab_runs_all ON public.reranklab_runs
  FOR ALL TO anon, authenticated
  USING (workspace_id = nullif(current_setting('app.workspace_id', true), ''))
  WITH CHECK (workspace_id = nullif(current_setting('app.workspace_id', true), ''));

DROP POLICY IF EXISTS reranklab_rate_limits_self ON public.reranklab_rate_limits;
CREATE POLICY reranklab_rate_limits_self ON public.reranklab_rate_limits
  FOR ALL TO anon, authenticated
  USING (bucket_key = nullif(current_setting('app.rate_bucket', true), ''))
  WITH CHECK (bucket_key = nullif(current_setting('app.rate_bucket', true), ''));

-- Explicit table grants for Data API roles (protected by RLS above)
GRANT SELECT, INSERT, UPDATE ON public.reranklab_workspaces TO anon, authenticated;
GRANT SELECT, INSERT ON public.reranklab_collections TO anon, authenticated;
GRANT SELECT, INSERT, DELETE ON public.reranklab_chunks TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE, DELETE ON public.reranklab_eval_queries TO anon, authenticated;
GRANT SELECT, INSERT, DELETE ON public.reranklab_runs TO anon, authenticated;
GRANT SELECT, INSERT, UPDATE ON public.reranklab_rate_limits TO anon, authenticated;

-- RPC 1: List collections visible to workspace
CREATE OR REPLACE FUNCTION public.reranklab_list_collections(p_workspace_id text)
RETURNS TABLE (
  id text,
  name text,
  description text,
  domain text,
  is_seeded boolean,
  chunk_count bigint,
  query_count bigint,
  created_at timestamptz
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  RETURN QUERY
  SELECT
    c.id,
    c.name,
    c.description,
    c.domain,
    c.is_seeded,
    (SELECT count(*) FROM public.reranklab_chunks ch WHERE ch.collection_id = c.id)::bigint AS chunk_count,
    (SELECT count(*) FROM public.reranklab_eval_queries q WHERE q.collection_id = c.id)::bigint AS query_count,
    c.created_at
  FROM public.reranklab_collections c
  ORDER BY c.is_seeded DESC, c.created_at ASC;
END;
$$;

-- Helper: build safe OR tsquery from free-text query terms
CREATE OR REPLACE FUNCTION public.reranklab_build_or_tsquery(p_text text)
RETURNS tsquery
LANGUAGE plpgsql
IMMUTABLE
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_parts text[];
  v_tok text;
  v_eng text;
  v_stop constant text[] := ARRAY[
    'the','and','for','are','but','not','you','all','can','had','her','was',
    'one','our','out','has','his','how','new','now','old','see','two','way',
    'who','did','its','let','put','say','she','too','use','what','when','where',
    'which','with','from','that','this','have','does','about','into','more',
    'will','they','their','there','been','were','would','could','your','if','of',
    'in','to','on','at','by','is','it','as','an','or','be','do','so','happens'
  ];
BEGIN
  IF p_text IS NULL OR length(trim(p_text)) = 0 THEN
    RETURN NULL;
  END IF;

  v_parts := ARRAY[]::text[];
  FOR v_tok IN
    SELECT DISTINCT lower(m[1])
    FROM regexp_matches(p_text, '[a-zA-Z0-9][a-zA-Z0-9_.\-]{1,40}', 'g') AS m
    LIMIT 24
  LOOP
    IF NOT (v_tok = ANY(v_stop)) THEN
      v_tok := replace(replace(v_tok, '''', ''), '\', '');
      IF length(v_tok) >= 2 THEN
        v_parts := array_append(v_parts, quote_literal(v_tok));
      END IF;
    END IF;
  END LOOP;

  IF array_length(v_parts, 1) IS NULL THEN
    RETURN NULL;
  END IF;

  v_eng := array_to_string(v_parts, ' | ');
  RETURN to_tsquery('simple', v_eng) || to_tsquery('english', v_eng);
EXCEPTION
  WHEN OTHERS THEN
    RETURN plainto_tsquery('english', p_text);
END;
$$;

-- RPC 2: Load chunks for a collection (with similarity scores computed in Postgres when query vector supplied)
CREATE OR REPLACE FUNCTION public.reranklab_get_chunks(
  p_workspace_id text,
  p_collection_id text,
  p_query_vec text DEFAULT NULL,
  p_query_text text DEFAULT NULL
)
RETURNS TABLE (
  id text,
  collection_id text,
  doc_id text,
  doc_title text,
  section_path text,
  raw_text text,
  context_prefix text,
  enriched_text text,
  entities text[],
  token_count integer,
  is_seeded boolean,
  raw_dense_score double precision,
  ctx_dense_score double precision,
  raw_fts_score double precision,
  ctx_fts_score double precision
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_vec extensions.vector(384);
  v_tsq tsquery;
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  IF p_query_vec IS NOT NULL AND length(p_query_vec) > 2 THEN
    v_vec := p_query_vec::extensions.vector(384);
  END IF;

  IF p_query_text IS NOT NULL AND length(trim(p_query_text)) > 0 THEN
    v_tsq := public.reranklab_build_or_tsquery(p_query_text);
  END IF;

  RETURN QUERY
  SELECT
    ch.id,
    ch.collection_id,
    ch.doc_id,
    ch.doc_title,
    ch.section_path,
    ch.raw_text,
    ch.context_prefix,
    ch.enriched_text,
    ch.entities,
    ch.token_count,
    ch.is_seeded,
    CASE WHEN v_vec IS NOT NULL THEN (1.0 - (ch.embedding_raw <=> v_vec))::double precision ELSE 0.0::double precision END AS raw_dense_score,
    CASE WHEN v_vec IS NOT NULL THEN (1.0 - (ch.embedding_ctx <=> v_vec))::double precision ELSE 0.0::double precision END AS ctx_dense_score,
    CASE WHEN v_tsq IS NOT NULL AND ch.tsv_raw @@ v_tsq THEN ts_rank_cd(ch.tsv_raw, v_tsq)::double precision ELSE 0.0::double precision END AS raw_fts_score,
    CASE WHEN v_tsq IS NOT NULL AND ch.tsv_ctx @@ v_tsq THEN ts_rank_cd(ch.tsv_ctx, v_tsq)::double precision ELSE 0.0::double precision END AS ctx_fts_score
  FROM public.reranklab_chunks ch
  WHERE ch.collection_id = p_collection_id
  ORDER BY ch.is_seeded DESC, ch.doc_id ASC, ch.id ASC;
END;
$$;

-- RPC 3: Ingest user chunks batch atomically into a collection
CREATE OR REPLACE FUNCTION public.reranklab_ingest_chunks(
  p_workspace_id text,
  p_collection_id text,
  p_chunks jsonb
)
RETURNS integer
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_item jsonb;
  v_existing integer;
  v_inserted integer := 0;
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  INSERT INTO public.reranklab_workspaces (id, last_seen_at)
  VALUES (p_workspace_id, now())
  ON CONFLICT (id) DO UPDATE SET last_seen_at = now();

  SELECT count(*) INTO v_existing
  FROM public.reranklab_chunks
  WHERE workspace_id = p_workspace_id AND is_seeded = false;

  IF v_existing + jsonb_array_length(coalesce(p_chunks, '[]'::jsonb)) > 150 THEN
    RAISE EXCEPTION 'workspace chunk limit (150) exceeded';
  END IF;

  FOR v_item IN SELECT * FROM jsonb_array_elements(coalesce(p_chunks, '[]'::jsonb))
  LOOP
    INSERT INTO public.reranklab_chunks (
      id, collection_id, workspace_id, doc_id, doc_title, section_path,
      raw_text, context_prefix, enriched_text, entities, token_count,
      embedding_raw, embedding_ctx, is_seeded
    ) VALUES (
      v_item->>'id',
      p_collection_id,
      p_workspace_id,
      v_item->>'doc_id',
      v_item->>'doc_title',
      v_item->>'section_path',
      v_item->>'raw_text',
      v_item->>'context_prefix',
      v_item->>'enriched_text',
      coalesce(ARRAY(SELECT jsonb_array_elements_text(v_item->'entities')), '{}'::text[]),
      coalesce((v_item->>'token_count')::integer, 0),
      (v_item->>'embedding_raw')::extensions.vector(384),
      (v_item->>'embedding_ctx')::extensions.vector(384),
      false
    )
    ON CONFLICT (id) DO NOTHING;
    v_inserted := v_inserted + 1;
  END LOOP;

  RETURN v_inserted;
END;
$$;

-- RPC 4: Delete a user-uploaded document from workspace
CREATE OR REPLACE FUNCTION public.reranklab_delete_document(
  p_workspace_id text,
  p_collection_id text,
  p_doc_id text
)
RETURNS integer
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_deleted integer;
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  DELETE FROM public.reranklab_chunks
  WHERE collection_id = p_collection_id
    AND doc_id = p_doc_id
    AND workspace_id = p_workspace_id
    AND is_seeded = false;

  GET DIAGNOSTICS v_deleted = ROW_COUNT;
  RETURN v_deleted;
END;
$$;

-- RPC 5: List evaluation queries for a collection
CREATE OR REPLACE FUNCTION public.reranklab_list_queries(
  p_workspace_id text,
  p_collection_id text
)
RETURNS TABLE (
  id text,
  collection_id text,
  query_text text,
  failure_mode text,
  expected_chunk_ids jsonb,
  graded_relevance jsonb,
  notes text,
  is_seeded boolean,
  created_at timestamptz
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  RETURN QUERY
  SELECT
    q.id, q.collection_id, q.query_text, q.failure_mode,
    q.expected_chunk_ids, q.graded_relevance, q.notes, q.is_seeded, q.created_at
  FROM public.reranklab_eval_queries q
  WHERE q.collection_id = p_collection_id
  ORDER BY q.is_seeded DESC, q.created_at ASC;
END;
$$;

-- RPC 6: Insert custom evaluation query
CREATE OR REPLACE FUNCTION public.reranklab_create_query(
  p_workspace_id text,
  p_id text,
  p_collection_id text,
  p_query_text text,
  p_failure_mode text,
  p_expected_chunk_ids jsonb,
  p_graded_relevance jsonb,
  p_notes text
)
RETURNS text
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  INSERT INTO public.reranklab_workspaces (id, last_seen_at)
  VALUES (p_workspace_id, now())
  ON CONFLICT (id) DO UPDATE SET last_seen_at = now();

  INSERT INTO public.reranklab_eval_queries (
    id, collection_id, workspace_id, query_text, failure_mode,
    expected_chunk_ids, graded_relevance, notes, is_seeded
  ) VALUES (
    p_id, p_collection_id, p_workspace_id, left(p_query_text, 500),
    coalesce(nullif(p_failure_mode, ''), 'custom'),
    p_expected_chunk_ids, p_graded_relevance, left(coalesce(p_notes, ''), 400), false
  );

  RETURN p_id;
END;
$$;

-- RPC 7: Save benchmark suite run
CREATE OR REPLACE FUNCTION public.reranklab_save_run(
  p_workspace_id text,
  p_id text,
  p_collection_id text,
  p_k_cutoff integer,
  p_candidate_pool integer,
  p_rrf_k integer,
  p_w_vec numeric,
  p_w_lex numeric,
  p_reranker_mode text,
  p_query_count integer,
  p_metrics_summary jsonb
)
RETURNS text
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  INSERT INTO public.reranklab_workspaces (id, last_seen_at)
  VALUES (p_workspace_id, now())
  ON CONFLICT (id) DO UPDATE SET last_seen_at = now();

  INSERT INTO public.reranklab_runs (
    id, collection_id, workspace_id, k_cutoff, candidate_pool, rrf_k,
    w_vec, w_lex, reranker_mode, query_count, metrics_summary
  ) VALUES (
    p_id, p_collection_id, p_workspace_id, p_k_cutoff, p_candidate_pool, p_rrf_k,
    p_w_vec, p_w_lex, coalesce(p_reranker_mode, 'deterministic'),
    p_query_count, coalesce(p_metrics_summary, '{}'::jsonb)
  );

  RETURN p_id;
END;
$$;

-- RPC 8: List recent benchmark runs for workspace
CREATE OR REPLACE FUNCTION public.reranklab_list_runs(
  p_workspace_id text,
  p_collection_id text DEFAULT NULL,
  p_limit integer DEFAULT 20
)
RETURNS TABLE (
  id text,
  collection_id text,
  k_cutoff integer,
  candidate_pool integer,
  rrf_k integer,
  w_vec numeric,
  w_lex numeric,
  reranker_mode text,
  query_count integer,
  metrics_summary jsonb,
  created_at timestamptz
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  RETURN QUERY
  SELECT
    r.id, r.collection_id, r.k_cutoff, r.candidate_pool, r.rrf_k,
    r.w_vec, r.w_lex, r.reranker_mode, r.query_count, r.metrics_summary, r.created_at
  FROM public.reranklab_runs r
  WHERE p_collection_id IS NULL OR r.collection_id = p_collection_id
  ORDER BY r.created_at DESC
  LIMIT LEAST(GREATEST(coalesce(p_limit, 20), 1), 100);
END;
$$;

-- RPC 9: Delete custom evaluation query
CREATE OR REPLACE FUNCTION public.reranklab_delete_query(
  p_workspace_id text,
  p_query_id text
)
RETURNS integer
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_deleted integer;
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  DELETE FROM public.reranklab_eval_queries
  WHERE id = p_query_id
    AND workspace_id = p_workspace_id
    AND is_seeded = false;

  GET DIAGNOSTICS v_deleted = ROW_COUNT;
  RETURN v_deleted;
END;
$$;

-- RPC 10: Atomic rate-limit window check
CREATE OR REPLACE FUNCTION public.reranklab_consume_rate_limit(
  p_bucket_key text,
  p_limit integer,
  p_window_seconds integer
)
RETURNS TABLE (
  allowed boolean,
  current_count integer,
  reset_at timestamptz
)
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_now timestamptz := now();
  v_next_reset timestamptz := v_now + make_interval(secs => GREATEST(coalesce(p_window_seconds, 60), 1));
  v_count integer;
  v_reset timestamptz;
BEGIN
  PERFORM set_config('app.rate_bucket', coalesce(p_bucket_key, ''), true);

  INSERT INTO public.reranklab_rate_limits (bucket_key, request_count, window_reset_at, updated_at)
  VALUES (p_bucket_key, 1, v_next_reset, v_now)
  ON CONFLICT (bucket_key) DO UPDATE
  SET
    request_count = CASE
      WHEN public.reranklab_rate_limits.window_reset_at <= v_now THEN 1
      ELSE public.reranklab_rate_limits.request_count + 1
    END,
    window_reset_at = CASE
      WHEN public.reranklab_rate_limits.window_reset_at <= v_now THEN v_next_reset
      ELSE public.reranklab_rate_limits.window_reset_at
    END,
    updated_at = v_now
  RETURNING public.reranklab_rate_limits.request_count, public.reranklab_rate_limits.window_reset_at
  INTO v_count, v_reset;

  RETURN QUERY SELECT (v_count <= p_limit), v_count, v_reset;
END;
$$;

-- RPC 11: Atomically update a custom evaluation query's ground-truth chunks
CREATE OR REPLACE FUNCTION public.reranklab_update_query_ground_truth(
  p_workspace_id text,
  p_collection_id text,
  p_query_id text,
  p_expected_chunk_ids jsonb,
  p_graded_relevance jsonb
)
RETURNS integer
LANGUAGE plpgsql
SECURITY INVOKER
SET search_path = public, extensions
AS $$
DECLARE
  v_updated integer;
BEGIN
  PERFORM set_config('app.workspace_id', coalesce(p_workspace_id, ''), true);

  UPDATE public.reranklab_eval_queries
  SET
    expected_chunk_ids = coalesce(p_expected_chunk_ids, '[]'::jsonb),
    graded_relevance = coalesce(p_graded_relevance, '{}'::jsonb)
  WHERE id = p_query_id
    AND collection_id = p_collection_id
    AND workspace_id = p_workspace_id
    AND is_seeded = false;

  GET DIAGNOSTICS v_updated = ROW_COUNT;
  RETURN v_updated;
END;
$$;
