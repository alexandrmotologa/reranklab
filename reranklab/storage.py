"""Dual-mode persistence layer: Supabase Postgres (pgvector + tsvector) and SQLite WAL fallback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

import httpx

from reranklab.bm25 import estimate_tokens
from reranklab.config import MAX_WORKSPACE_CHUNKS, Settings
from reranklab.embeddings import embed_text, format_pgvector
from reranklab.models import ChunkItem, CollectionSummary, EvalQueryItem, SavedRunItem
from reranklab.pipeline import ScoredChunkRow
from reranklab.seed import SEED_COLLECTIONS, SEED_EVAL_QUERIES, build_seeded_chunks


class StorageBackend(Protocol):
    backend_name: str
    lexical_engine: str

    async def list_collections(self, workspace_id: str) -> list[CollectionSummary]: ...

    async def get_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        query_text: str | None = None,
    ) -> list[ScoredChunkRow]: ...

    async def ingest_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        chunks: list[dict[str, Any]],
    ) -> int: ...

    async def delete_document(
        self,
        workspace_id: str,
        collection_id: str,
        doc_id: str,
    ) -> int: ...

    async def list_eval_queries(
        self,
        workspace_id: str,
        collection_id: str,
    ) -> list[EvalQueryItem]: ...

    async def create_eval_query(
        self,
        workspace_id: str,
        item: EvalQueryItem,
    ) -> EvalQueryItem: ...

    async def delete_eval_query(
        self,
        workspace_id: str,
        query_id: str,
    ) -> int: ...

    async def update_eval_query_ground_truth(
        self,
        workspace_id: str,
        collection_id: str,
        query_id: str,
        expected_chunk_ids: list[str],
        graded_relevance: dict[str, int],
    ) -> None: ...

    async def save_run(
        self,
        workspace_id: str,
        run_id: str,
        collection_id: str,
        k_cutoff: int,
        candidate_pool: int,
        rrf_k: int,
        w_vec: float,
        w_lex: float,
        reranker_mode: str,
        query_count: int,
        metrics_summary: dict[str, Any],
    ) -> None: ...

    async def list_runs(
        self,
        workspace_id: str,
        collection_id: str | None = None,
        limit: int = 20,
    ) -> list[SavedRunItem]: ...

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]: ...

    async def aclose(self) -> None: ...


class SQLiteStorage:
    """Offline SQLite WAL storage mirroring the isolated reranklab_* Postgres schema."""

    backend_name = "sqlite_wal"
    lexical_engine = "okapi_bm25"

    def __init__(self, db_path: str) -> None:
        self._db_path = db_path
        self._lock = threading.RLock()
        if db_path != ":memory:":
            Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()
        self._seed_if_empty()

    def _init_schema(self) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL;")
            cur.execute("PRAGMA foreign_keys=ON;")
            cur.executescript(
                """
                CREATE TABLE IF NOT EXISTS reranklab_collections (
                    id TEXT PRIMARY KEY,
                    workspace_id TEXT,
                    name TEXT NOT NULL,
                    description TEXT NOT NULL,
                    domain TEXT NOT NULL DEFAULT 'general',
                    is_seeded INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reranklab_chunks (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL REFERENCES reranklab_collections(id) ON DELETE CASCADE,
                    workspace_id TEXT,
                    doc_id TEXT NOT NULL,
                    doc_title TEXT NOT NULL,
                    section_path TEXT NOT NULL,
                    raw_text TEXT NOT NULL,
                    context_prefix TEXT NOT NULL,
                    enriched_text TEXT NOT NULL,
                    entities_json TEXT NOT NULL,
                    token_count INTEGER NOT NULL DEFAULT 0,
                    embedding_raw_json TEXT NOT NULL,
                    embedding_ctx_json TEXT NOT NULL,
                    is_seeded INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sqlite_chunks_col
                    ON reranklab_chunks(collection_id, workspace_id);
                CREATE TABLE IF NOT EXISTS reranklab_eval_queries (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL REFERENCES reranklab_collections(id) ON DELETE CASCADE,
                    workspace_id TEXT,
                    query_text TEXT NOT NULL,
                    failure_mode TEXT NOT NULL,
                    expected_chunk_ids_json TEXT NOT NULL,
                    graded_relevance_json TEXT NOT NULL,
                    notes TEXT NOT NULL DEFAULT '',
                    is_seeded INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reranklab_runs (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL REFERENCES reranklab_collections(id) ON DELETE CASCADE,
                    workspace_id TEXT NOT NULL,
                    k_cutoff INTEGER NOT NULL,
                    candidate_pool INTEGER NOT NULL,
                    rrf_k INTEGER NOT NULL,
                    w_vec REAL NOT NULL,
                    w_lex REAL NOT NULL,
                    reranker_mode TEXT NOT NULL,
                    query_count INTEGER NOT NULL,
                    metrics_summary_json TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS reranklab_rate_limits (
                    bucket_key TEXT PRIMARY KEY,
                    request_count INTEGER NOT NULL,
                    window_reset_epoch REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def _seed_if_empty(self) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute("SELECT count(*) FROM reranklab_collections WHERE is_seeded = 1")
            if cur.fetchone()[0] > 0:
                return

            for col in SEED_COLLECTIONS:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO reranklab_collections
                    (id, workspace_id, name, description, domain, is_seeded, created_at)
                    VALUES (?, NULL, ?, ?, ?, 1, ?)
                    """,
                    (col.id, col.name, col.description, col.domain, now),
                )

            for row in build_seeded_chunks():
                cur.execute(
                    """
                    INSERT OR IGNORE INTO reranklab_chunks
                    (id, collection_id, workspace_id, doc_id, doc_title, section_path,
                     raw_text, context_prefix, enriched_text, entities_json, token_count,
                     embedding_raw_json, embedding_ctx_json, is_seeded, created_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        row["id"],
                        row["collection_id"],
                        row["doc_id"],
                        row["doc_title"],
                        row["section_path"],
                        row["raw_text"],
                        row["context_prefix"],
                        row["enriched_text"],
                        json.dumps(row["entities"]),
                        row["token_count"],
                        json.dumps(row["embedding_raw"]),
                        json.dumps(row["embedding_ctx"]),
                        now,
                    ),
                )

            for q in SEED_EVAL_QUERIES:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO reranklab_eval_queries
                    (id, collection_id, workspace_id, query_text, failure_mode,
                     expected_chunk_ids_json, graded_relevance_json, notes, is_seeded, created_at)
                    VALUES (?, ?, NULL, ?, ?, ?, ?, ?, 1, ?)
                    """,
                    (
                        q.id,
                        q.collection_id,
                        q.query_text,
                        q.failure_mode,
                        json.dumps(list(q.expected_chunk_ids)),
                        json.dumps(q.graded_relevance),
                        q.notes,
                        now,
                    ),
                )
            self._conn.commit()

    async def list_collections(self, workspace_id: str) -> list[CollectionSummary]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT
                    c.id, c.name, c.description, c.domain, c.is_seeded,
                    (SELECT count(*) FROM reranklab_chunks ch
                     WHERE ch.collection_id = c.id
                       AND (ch.is_seeded = 1 OR ch.workspace_id = ?)) AS chunk_count,
                    (SELECT count(*) FROM reranklab_eval_queries q
                     WHERE q.collection_id = c.id
                       AND (q.is_seeded = 1 OR q.workspace_id = ?)) AS query_count
                FROM reranklab_collections c
                WHERE c.is_seeded = 1 OR c.workspace_id = ?
                ORDER BY c.is_seeded DESC, c.created_at ASC
                """,
                (workspace_id, workspace_id, workspace_id),
            )
            return [
                CollectionSummary(
                    id=r["id"],
                    name=r["name"],
                    description=r["description"],
                    domain=r["domain"],
                    is_seeded=bool(r["is_seeded"]),
                    chunk_count=int(r["chunk_count"]),
                    query_count=int(r["query_count"]),
                )
                for r in cur.fetchall()
            ]

    async def get_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        query_text: str | None = None,
    ) -> list[ScoredChunkRow]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT * FROM reranklab_chunks
                WHERE collection_id = ?
                  AND (is_seeded = 1 OR workspace_id = ?)
                ORDER BY is_seeded DESC, doc_id ASC, id ASC
                """,
                (collection_id, workspace_id),
            )
            return [
                ScoredChunkRow(
                    id=r["id"],
                    collection_id=r["collection_id"],
                    doc_id=r["doc_id"],
                    doc_title=r["doc_title"],
                    section_path=r["section_path"],
                    raw_text=r["raw_text"],
                    context_prefix=r["context_prefix"],
                    enriched_text=r["enriched_text"],
                    entities=json.loads(r["entities_json"]),
                    token_count=int(r["token_count"]),
                    is_seeded=bool(r["is_seeded"]),
                    embedding_raw=json.loads(r["embedding_raw_json"]),
                    embedding_ctx=json.loads(r["embedding_ctx_json"]),
                )
                for r in cur.fetchall()
            ]

    async def ingest_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        chunks: list[dict[str, Any]],
    ) -> int:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT count(*) FROM reranklab_chunks WHERE workspace_id = ? AND is_seeded = 0",
                (workspace_id,),
            )
            existing = int(cur.fetchone()[0])
            if existing + len(chunks) > MAX_WORKSPACE_CHUNKS:
                raise ValueError(f"Workspace chunk limit ({MAX_WORKSPACE_CHUNKS}) exceeded.")

            inserted = 0
            for ch in chunks:
                cur.execute(
                    """
                    INSERT OR IGNORE INTO reranklab_chunks
                    (id, collection_id, workspace_id, doc_id, doc_title, section_path,
                     raw_text, context_prefix, enriched_text, entities_json, token_count,
                     embedding_raw_json, embedding_ctx_json, is_seeded, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                    """,
                    (
                        ch["id"],
                        collection_id,
                        workspace_id,
                        ch["doc_id"],
                        ch["doc_title"],
                        ch["section_path"],
                        ch["raw_text"],
                        ch["context_prefix"],
                        ch["enriched_text"],
                        json.dumps(ch["entities"]),
                        int(ch["token_count"]),
                        json.dumps(ch["embedding_raw"]),
                        json.dumps(ch["embedding_ctx"]),
                        now,
                    ),
                )
                inserted += cur.rowcount
            self._conn.commit()
            return inserted

    async def delete_document(
        self,
        workspace_id: str,
        collection_id: str,
        doc_id: str,
    ) -> int:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                DELETE FROM reranklab_chunks
                WHERE collection_id = ? AND doc_id = ? AND workspace_id = ? AND is_seeded = 0
                """,
                (collection_id, doc_id, workspace_id),
            )
            self._conn.commit()
            return cur.rowcount

    async def list_eval_queries(
        self,
        workspace_id: str,
        collection_id: str,
    ) -> list[EvalQueryItem]:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                SELECT * FROM reranklab_eval_queries
                WHERE collection_id = ? AND (is_seeded = 1 OR workspace_id = ?)
                ORDER BY is_seeded DESC, created_at ASC
                """,
                (collection_id, workspace_id),
            )
            return [
                EvalQueryItem(
                    id=r["id"],
                    collection_id=r["collection_id"],
                    query_text=r["query_text"],
                    failure_mode=r["failure_mode"],
                    expected_chunk_ids=json.loads(r["expected_chunk_ids_json"]),
                    graded_relevance=json.loads(r["graded_relevance_json"]),
                    notes=r["notes"],
                    is_seeded=bool(r["is_seeded"]),
                )
                for r in cur.fetchall()
            ]

    async def create_eval_query(
        self,
        workspace_id: str,
        item: EvalQueryItem,
    ) -> EvalQueryItem:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO reranklab_eval_queries
                (id, collection_id, workspace_id, query_text, failure_mode,
                 expected_chunk_ids_json, graded_relevance_json, notes, is_seeded, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, 0, ?)
                """,
                (
                    item.id,
                    item.collection_id,
                    workspace_id,
                    item.query_text,
                    item.failure_mode,
                    json.dumps(item.expected_chunk_ids),
                    json.dumps(item.graded_relevance),
                    item.notes,
                    now,
                ),
            )
            self._conn.commit()
        return item

    async def delete_eval_query(self, workspace_id: str, query_id: str) -> int:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                DELETE FROM reranklab_eval_queries
                WHERE id = ? AND workspace_id = ? AND is_seeded = 0
                """,
                (query_id, workspace_id),
            )
            self._conn.commit()
            return cur.rowcount

    async def update_eval_query_ground_truth(
        self,
        workspace_id: str,
        collection_id: str,
        query_id: str,
        expected_chunk_ids: list[str],
        graded_relevance: dict[str, int],
    ) -> None:
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                UPDATE reranklab_eval_queries
                SET expected_chunk_ids_json = ?, graded_relevance_json = ?
                WHERE id = ? AND collection_id = ? AND workspace_id = ? AND is_seeded = 0
                """,
                (
                    json.dumps(expected_chunk_ids),
                    json.dumps(graded_relevance),
                    query_id,
                    collection_id,
                    workspace_id,
                ),
            )
            self._conn.commit()

    async def save_run(
        self,
        workspace_id: str,
        run_id: str,
        collection_id: str,
        k_cutoff: int,
        candidate_pool: int,
        rrf_k: int,
        w_vec: float,
        w_lex: float,
        reranker_mode: str,
        query_count: int,
        metrics_summary: dict[str, Any],
    ) -> None:
        now = datetime.now(UTC).isoformat()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                """
                INSERT INTO reranklab_runs
                (id, collection_id, workspace_id, k_cutoff, candidate_pool, rrf_k,
                 w_vec, w_lex, reranker_mode, query_count, metrics_summary_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    collection_id,
                    workspace_id,
                    k_cutoff,
                    candidate_pool,
                    rrf_k,
                    w_vec,
                    w_lex,
                    reranker_mode,
                    query_count,
                    json.dumps(metrics_summary),
                    now,
                ),
            )
            self._conn.commit()

    async def list_runs(
        self,
        workspace_id: str,
        collection_id: str | None = None,
        limit: int = 20,
    ) -> list[SavedRunItem]:
        with self._lock:
            cur = self._conn.cursor()
            if collection_id:
                cur.execute(
                    """
                    SELECT * FROM reranklab_runs
                    WHERE workspace_id = ? AND collection_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (workspace_id, collection_id, limit),
                )
            else:
                cur.execute(
                    """
                    SELECT * FROM reranklab_runs
                    WHERE workspace_id = ?
                    ORDER BY created_at DESC LIMIT ?
                    """,
                    (workspace_id, limit),
                )
            return [
                SavedRunItem(
                    id=r["id"],
                    collection_id=r["collection_id"],
                    k_cutoff=int(r["k_cutoff"]),
                    candidate_pool=int(r["candidate_pool"]),
                    rrf_k=int(r["rrf_k"]),
                    w_vec=float(r["w_vec"]),
                    w_lex=float(r["w_lex"]),
                    reranker_mode=r["reranker_mode"],
                    query_count=int(r["query_count"]),
                    metrics_summary=json.loads(r["metrics_summary_json"]),
                    created_at=r["created_at"],
                )
                for r in cur.fetchall()
            ]

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        now_epoch = time.time()
        with self._lock:
            cur = self._conn.cursor()
            cur.execute(
                "SELECT request_count, window_reset_epoch FROM reranklab_rate_limits WHERE bucket_key = ?",
                (bucket_key,),
            )
            row = cur.fetchone()
            if row is None or float(row["window_reset_epoch"]) <= now_epoch:
                count = 1
                reset_epoch = (datetime.now(UTC) + timedelta(seconds=window_seconds)).timestamp()
                cur.execute(
                    """
                    INSERT INTO reranklab_rate_limits (bucket_key, request_count, window_reset_epoch)
                    VALUES (?, ?, ?)
                    ON CONFLICT(bucket_key) DO UPDATE SET request_count = ?, window_reset_epoch = ?
                    """,
                    (bucket_key, count, reset_epoch, count, reset_epoch),
                )
            else:
                count = int(row["request_count"]) + 1
                cur.execute(
                    "UPDATE reranklab_rate_limits SET request_count = ? WHERE bucket_key = ?",
                    (count, bucket_key),
                )
            self._conn.commit()
            return (count <= limit, count)

    async def aclose(self) -> None:
        return None


class SupabaseStorage:
    """Supabase PostgREST RPC storage backed by pgvector HNSW and tsvector GIN."""

    backend_name = "supabase_pgvector"
    lexical_engine = "pg_tsvector"

    def __init__(self, settings: Settings) -> None:
        self._base_url = settings.supabase_url.rstrip("/")
        self._headers = {
            "apikey": settings.supabase_anon_key,
            "Authorization": f"Bearer {settings.supabase_anon_key}",
            "Content-Type": "application/json",
        }
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None or self._client.is_closed:
            self._client = httpx.AsyncClient(
                timeout=12.0,
                limits=httpx.Limits(max_connections=20, max_keepalive_connections=10),
            )
        return self._client

    async def _rpc(self, fn: str, payload: dict[str, Any]) -> Any:
        url = f"{self._base_url}/rest/v1/rpc/{fn}"
        client = self._get_client()
        resp = await client.post(url, headers=self._headers, json=payload)
        if resp.status_code >= 400:
            detail = resp.text[:240]
            if "workspace chunk limit" in detail:
                raise ValueError(f"Workspace chunk limit ({MAX_WORKSPACE_CHUNKS}) exceeded.")
            raise RuntimeError(f"Database RPC {fn} failed ({resp.status_code}).")
        return resp.json()

    async def aclose(self) -> None:
        if self._client is not None and not self._client.is_closed:
            await self._client.aclose()
            self._client = None

    async def list_collections(self, workspace_id: str) -> list[CollectionSummary]:
        data = await self._rpc("reranklab_list_collections", {"p_workspace_id": workspace_id})
        return [
            CollectionSummary(
                id=r["id"],
                name=r["name"],
                description=r["description"],
                domain=r["domain"],
                is_seeded=bool(r["is_seeded"]),
                chunk_count=int(r["chunk_count"]),
                query_count=int(r["query_count"]),
            )
            for r in data
        ]

    async def get_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        query_text: str | None = None,
    ) -> list[ScoredChunkRow]:
        q_vec = format_pgvector(embed_text(query_text)) if query_text else None
        data = await self._rpc(
            "reranklab_get_chunks",
            {
                "p_workspace_id": workspace_id,
                "p_collection_id": collection_id,
                "p_query_vec": q_vec,
                "p_query_text": query_text,
            },
        )
        return [
            ScoredChunkRow(
                id=r["id"],
                collection_id=r["collection_id"],
                doc_id=r["doc_id"],
                doc_title=r["doc_title"],
                section_path=r["section_path"],
                raw_text=r["raw_text"],
                context_prefix=r["context_prefix"],
                enriched_text=r["enriched_text"],
                entities=list(r.get("entities") or []),
                token_count=int(r["token_count"]),
                is_seeded=bool(r["is_seeded"]),
                raw_dense_score=float(r.get("raw_dense_score") or 0.0),
                ctx_dense_score=float(r.get("ctx_dense_score") or 0.0),
                raw_fts_score=float(r.get("raw_fts_score") or 0.0),
                ctx_fts_score=float(r.get("ctx_fts_score") or 0.0),
            )
            for r in data
        ]

    async def ingest_chunks(
        self,
        workspace_id: str,
        collection_id: str,
        chunks: list[dict[str, Any]],
    ) -> int:
        payload_chunks = []
        for ch in chunks:
            payload_chunks.append(
                {
                    "id": ch["id"],
                    "doc_id": ch["doc_id"],
                    "doc_title": ch["doc_title"],
                    "section_path": ch["section_path"],
                    "raw_text": ch["raw_text"],
                    "context_prefix": ch["context_prefix"],
                    "enriched_text": ch["enriched_text"],
                    "entities": ch["entities"],
                    "token_count": int(ch["token_count"]),
                    "embedding_raw": format_pgvector(ch["embedding_raw"]),
                    "embedding_ctx": format_pgvector(ch["embedding_ctx"]),
                }
            )
        inserted = await self._rpc(
            "reranklab_ingest_chunks",
            {
                "p_workspace_id": workspace_id,
                "p_collection_id": collection_id,
                "p_chunks": payload_chunks,
            },
        )
        return int(inserted)

    async def delete_document(
        self,
        workspace_id: str,
        collection_id: str,
        doc_id: str,
    ) -> int:
        deleted = await self._rpc(
            "reranklab_delete_document",
            {
                "p_workspace_id": workspace_id,
                "p_collection_id": collection_id,
                "p_doc_id": doc_id,
            },
        )
        return int(deleted)

    async def list_eval_queries(
        self,
        workspace_id: str,
        collection_id: str,
    ) -> list[EvalQueryItem]:
        data = await self._rpc(
            "reranklab_list_queries",
            {"p_workspace_id": workspace_id, "p_collection_id": collection_id},
        )
        return [
            EvalQueryItem(
                id=r["id"],
                collection_id=r["collection_id"],
                query_text=r["query_text"],
                failure_mode=r["failure_mode"],
                expected_chunk_ids=list(r.get("expected_chunk_ids") or []),
                graded_relevance={str(k): int(v) for k, v in (r.get("graded_relevance") or {}).items()},
                notes=r.get("notes") or "",
                is_seeded=bool(r["is_seeded"]),
            )
            for r in data
        ]

    async def create_eval_query(
        self,
        workspace_id: str,
        item: EvalQueryItem,
    ) -> EvalQueryItem:
        await self._rpc(
            "reranklab_create_query",
            {
                "p_workspace_id": workspace_id,
                "p_id": item.id,
                "p_collection_id": item.collection_id,
                "p_query_text": item.query_text,
                "p_failure_mode": item.failure_mode,
                "p_expected_chunk_ids": item.expected_chunk_ids,
                "p_graded_relevance": item.graded_relevance,
                "p_notes": item.notes,
            },
        )
        return item

    async def delete_eval_query(self, workspace_id: str, query_id: str) -> int:
        deleted = await self._rpc(
            "reranklab_delete_query",
            {"p_workspace_id": workspace_id, "p_query_id": query_id},
        )
        return int(deleted)

    async def update_eval_query_ground_truth(
        self,
        workspace_id: str,
        collection_id: str,
        query_id: str,
        expected_chunk_ids: list[str],
        graded_relevance: dict[str, int],
    ) -> None:
        await self._rpc(
            "reranklab_update_query_ground_truth",
            {
                "p_workspace_id": workspace_id,
                "p_collection_id": collection_id,
                "p_query_id": query_id,
                "p_expected_chunk_ids": expected_chunk_ids,
                "p_graded_relevance": graded_relevance,
            },
        )

    async def save_run(
        self,
        workspace_id: str,
        run_id: str,
        collection_id: str,
        k_cutoff: int,
        candidate_pool: int,
        rrf_k: int,
        w_vec: float,
        w_lex: float,
        reranker_mode: str,
        query_count: int,
        metrics_summary: dict[str, Any],
    ) -> None:
        await self._rpc(
            "reranklab_save_run",
            {
                "p_workspace_id": workspace_id,
                "p_id": run_id,
                "p_collection_id": collection_id,
                "p_k_cutoff": k_cutoff,
                "p_candidate_pool": candidate_pool,
                "p_rrf_k": rrf_k,
                "p_w_vec": w_vec,
                "p_w_lex": w_lex,
                "p_reranker_mode": reranker_mode,
                "p_query_count": query_count,
                "p_metrics_summary": metrics_summary,
            },
        )

    async def list_runs(
        self,
        workspace_id: str,
        collection_id: str | None = None,
        limit: int = 20,
    ) -> list[SavedRunItem]:
        data = await self._rpc(
            "reranklab_list_runs",
            {
                "p_workspace_id": workspace_id,
                "p_collection_id": collection_id,
                "p_limit": limit,
            },
        )
        return [
            SavedRunItem(
                id=r["id"],
                collection_id=r["collection_id"],
                k_cutoff=int(r["k_cutoff"]),
                candidate_pool=int(r["candidate_pool"]),
                rrf_k=int(r["rrf_k"]),
                w_vec=float(r["w_vec"]),
                w_lex=float(r["w_lex"]),
                reranker_mode=r["reranker_mode"],
                query_count=int(r["query_count"]),
                metrics_summary=dict(r.get("metrics_summary") or {}),
                created_at=str(r["created_at"]),
            )
            for r in data
        ]

    async def consume_rate_limit(
        self,
        bucket_key: str,
        limit: int,
        window_seconds: int,
    ) -> tuple[bool, int]:
        rows = await self._rpc(
            "reranklab_consume_rate_limit",
            {
                "p_bucket_key": bucket_key,
                "p_limit": limit,
                "p_window_seconds": window_seconds,
            },
        )
        if not rows:
            return (True, 1)
        return (bool(rows[0]["allowed"]), int(rows[0]["current_count"]))


def chunk_row_to_item(row: ScoredChunkRow) -> ChunkItem:
    return ChunkItem(
        id=row.id,
        collection_id=row.collection_id,
        doc_id=row.doc_id,
        doc_title=row.doc_title,
        section_path=row.section_path,
        raw_text=row.raw_text,
        context_prefix=row.context_prefix,
        enriched_text=row.enriched_text,
        entities=row.entities,
        token_count=row.token_count,
        context_prefix_tokens=estimate_tokens(row.context_prefix),
        is_seeded=row.is_seeded,
    )


def create_storage(settings: Settings) -> StorageBackend:
    if settings.use_supabase:
        return SupabaseStorage(settings)
    return SQLiteStorage(settings.sqlite_path)
