"""FastAPI REST server for reranklab."""

from __future__ import annotations

import hashlib
import re
import uuid
from typing import Any

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from reranklab import __version__
from reranklab.bm25 import estimate_tokens
from reranklab.chunker import split_document
from reranklab.config import (
    EMBEDDING_MODEL_ID,
    MAX_UPLOAD_BYTES,
    RATE_LIMIT_EXTERNAL_PER_MIN,
    RATE_LIMIT_WINDOW_SECONDS,
    Settings,
    load_settings,
    validate_workspace_id,
)
from reranklab.contextualizer import build_contextual_prefix
from reranklab.embeddings import embed_text
from reranklab.models import (
    BenchmarkSuiteResponse,
    ChunkItem,
    CollectionSummary,
    CompareRequest,
    CompareResponse,
    CreateEvalQueryRequest,
    EvalQueryItem,
    HealthResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    SavedRunItem,
    SuiteRunRequest,
)
from reranklab.pipeline import execute_compare, execute_suite_benchmark
from reranklab.storage import StorageBackend, chunk_row_to_item, create_storage

_FIRST_SENTENCE_RE = re.compile(r"^[^.!?\n]{15,220}[.!?]")


def _hash_ip(request: Request, salt: str) -> str:
    forwarded = request.headers.get("x-forwarded-for", "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    return hashlib.sha256(f"{salt}:{client_ip}".encode()).hexdigest()[:32]


def _extract_doc_scope(content: str, doc_title: str) -> str:
    cleaned_lines = [ln.strip() for ln in content.splitlines() if ln.strip() and not ln.strip().startswith("#")]
    joined = " ".join(cleaned_lines)
    match = _FIRST_SENTENCE_RE.match(joined)
    if match:
        return match.group(0).strip()
    if joined:
        return joined[:140].strip()
    return f"Reference document covering {doc_title}."


def create_app(
    settings: Settings | None = None,
    storage: StorageBackend | None = None,
) -> FastAPI:
    cfg = settings or load_settings()
    store = storage or create_storage(cfg)

    app = FastAPI(
        title="reranklab API",
        version=__version__,
        docs_url="/api/docs",
        openapi_url="/api/openapi.json",
    )

    app.state.settings = cfg
    app.state.storage = store

    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(cfg.allowed_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "X-Workspace-Id"],
    )

    @app.middleware("http")
    async def security_headers_and_size_guard(request: Request, call_next):
        content_len = request.headers.get("content-length")
        if content_len and content_len.isdigit() and int(content_len) > MAX_UPLOAD_BYTES:
            return JSONResponse(
                status_code=413,
                content={"detail": "Payload exceeds maximum allowed size (2 MB)."},
            )
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
        response.headers["X-Frame-Options"] = "DENY"
        return response

    def get_workspace(x_workspace_id: str | None = Header(default=None)) -> str:
        return validate_workspace_id(x_workspace_id)

    async def _require_collection(workspace_id: str, collection_id: str) -> CollectionSummary:
        cols = await store.list_collections(workspace_id)
        for col in cols:
            if col.id == collection_id:
                return col
        raise HTTPException(status_code=404, detail="Collection not found.")

    async def _check_external_limit(request: Request, action: str) -> None:
        bucket = f"{action}:{_hash_ip(request, cfg.ip_salt)}"
        allowed, _ = await store.consume_rate_limit(
            bucket_key=bucket,
            limit=RATE_LIMIT_EXTERNAL_PER_MIN,
            window_seconds=RATE_LIMIT_WINDOW_SECONDS,
        )
        if not allowed:
            raise HTTPException(
                status_code=429,
                detail="External model rate limit exceeded. Wait one minute or switch to deterministic mode.",
            )

    @app.get("/api/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        return HealthResponse(
            status="ok",
            version=__version__,
            storage_backend=store.backend_name,
            lexical_engine=store.lexical_engine,
            embedding_model=EMBEDDING_MODEL_ID,
            available_rerankers=list(cfg.external_rerank_available),  # type: ignore[arg-type]
            contextual_llm_enabled=bool(cfg.gemini_api_key),
        )

    @app.get("/api/collections", response_model=list[CollectionSummary])
    async def list_collections(workspace_id: str = Depends(get_workspace)) -> list[CollectionSummary]:
        return await store.list_collections(workspace_id)

    @app.get("/api/collections/{collection_id}/chunks", response_model=list[ChunkItem])
    async def list_chunks(
        collection_id: str,
        workspace_id: str = Depends(get_workspace),
    ) -> list[ChunkItem]:
        await _require_collection(workspace_id, collection_id)
        rows = await store.get_chunks(workspace_id, collection_id)
        return [chunk_row_to_item(r) for r in rows]

    @app.get("/api/collections/{collection_id}/queries", response_model=list[EvalQueryItem])
    async def list_queries(
        collection_id: str,
        workspace_id: str = Depends(get_workspace),
    ) -> list[EvalQueryItem]:
        await _require_collection(workspace_id, collection_id)
        return await store.list_eval_queries(workspace_id, collection_id)

    @app.post("/api/queries", response_model=EvalQueryItem, status_code=201)
    async def create_query(
        body: CreateEvalQueryRequest,
        workspace_id: str = Depends(get_workspace),
    ) -> EvalQueryItem:
        await _require_collection(workspace_id, body.collection_id)
        rows = await store.get_chunks(workspace_id, body.collection_id)
        valid_ids = {r.id for r in rows}
        invalid = [cid for cid in body.expected_chunk_ids if cid not in valid_ids]
        if invalid:
            raise HTTPException(
                status_code=422,
                detail=f"Unknown chunk IDs for collection: {', '.join(invalid[:5])}",
            )

        item = EvalQueryItem(
            id=f"q_{uuid.uuid4().hex[:10]}",
            collection_id=body.collection_id,
            query_text=body.query_text,
            failure_mode=body.failure_mode,
            expected_chunk_ids=body.expected_chunk_ids,
            graded_relevance=body.graded_relevance,
            notes=body.notes,
            is_seeded=False,
        )
        return await store.create_eval_query(workspace_id, item)

    @app.delete("/api/queries/{query_id}")
    async def delete_query(
        query_id: str,
        workspace_id: str = Depends(get_workspace),
    ) -> dict[str, Any]:
        deleted = await store.delete_eval_query(workspace_id, query_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Custom evaluation query not found.")
        return {"deleted": deleted, "query_id": query_id}

    @app.post("/api/corpus/ingest", response_model=IngestDocumentResponse, status_code=201)
    async def ingest_document(
        body: IngestDocumentRequest,
        request: Request,
        workspace_id: str = Depends(get_workspace),
    ) -> IngestDocumentResponse:
        await _require_collection(workspace_id, body.collection_id)
        if body.use_llm_context and cfg.gemini_api_key:
            await _check_external_limit(request, "ctx")

        raw_chunks = split_document(body.doc_title.strip(), body.content)
        if not raw_chunks:
            raise HTTPException(status_code=422, detail="Document produced zero chunks after parsing.")
        if len(raw_chunks) > 60:
            raise HTTPException(status_code=422, detail="Single document exceeds 60 chunk limit.")

        doc_id = f"doc_{uuid.uuid4().hex[:10]}"
        doc_scope = _extract_doc_scope(body.content, body.doc_title.strip())
        to_insert: list[dict[str, Any]] = []
        created_items: list[ChunkItem] = []
        used_mode = "deterministic"
        fallback_reason: str | None = None

        for idx, part in enumerate(raw_chunks, start=1):
            ctx = await build_contextual_prefix(
                doc_title=body.doc_title.strip(),
                section_path=part.section_path,
                raw_text=part.raw_text,
                doc_scope=doc_scope,
                settings=cfg,
                use_llm=body.use_llm_context,
            )
            used_mode = ctx.mode
            if ctx.fallback_reason and not fallback_reason:
                fallback_reason = ctx.fallback_reason

            cid = f"{doc_id}_{idx:02d}"
            tok_count = estimate_tokens(part.raw_text)
            record = {
                "id": cid,
                "collection_id": body.collection_id,
                "doc_id": doc_id,
                "doc_title": body.doc_title.strip(),
                "section_path": part.section_path,
                "raw_text": part.raw_text,
                "context_prefix": ctx.context_prefix,
                "enriched_text": ctx.enriched_text,
                "entities": ctx.entities,
                "token_count": tok_count,
                "embedding_raw": embed_text(part.raw_text),
                "embedding_ctx": embed_text(ctx.enriched_text),
            }
            to_insert.append(record)
            created_items.append(
                ChunkItem(
                    id=cid,
                    collection_id=body.collection_id,
                    doc_id=doc_id,
                    doc_title=body.doc_title.strip(),
                    section_path=part.section_path,
                    raw_text=part.raw_text,
                    context_prefix=ctx.context_prefix,
                    enriched_text=ctx.enriched_text,
                    entities=ctx.entities,
                    token_count=tok_count,
                    is_seeded=False,
                )
            )

        try:
            inserted = await store.ingest_chunks(workspace_id, body.collection_id, to_insert)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        return IngestDocumentResponse(
            doc_id=doc_id,
            doc_title=body.doc_title.strip(),
            collection_id=body.collection_id,
            chunks_created=inserted,
            contextualizer_mode=used_mode,
            fallback_reason=fallback_reason,
            chunks=created_items,
        )

    @app.delete("/api/corpus/{collection_id}/{doc_id}")
    async def delete_document(
        collection_id: str,
        doc_id: str,
        workspace_id: str = Depends(get_workspace),
    ) -> dict[str, Any]:
        deleted = await store.delete_document(workspace_id, collection_id, doc_id)
        if deleted == 0:
            raise HTTPException(status_code=404, detail="Custom document not found.")
        return {"deleted_chunks": deleted, "doc_id": doc_id}

    @app.post("/api/compare", response_model=CompareResponse)
    async def compare(
        body: CompareRequest,
        request: Request,
        workspace_id: str = Depends(get_workspace),
    ) -> CompareResponse:
        await _require_collection(workspace_id, body.collection_id)
        if body.reranker_mode != "deterministic" and (
            (body.reranker_mode == "cohere" and cfg.cohere_api_key)
            or (body.reranker_mode == "gemini" and cfg.gemini_api_key)
        ):
            await _check_external_limit(request, "rerank")

        rows = await store.get_chunks(workspace_id, body.collection_id, query_text=body.query_text)
        if not rows:
            raise HTTPException(status_code=422, detail="Collection contains no chunks.")

        eval_query: EvalQueryItem | None = None
        if body.eval_query_id:
            queries = await store.list_eval_queries(workspace_id, body.collection_id)
            eval_query = next((q for q in queries if q.id == body.eval_query_id), None)

        return await execute_compare(
            rows=rows,
            request=body,
            settings=cfg,
            storage_backend=store.backend_name,
            lexical_engine=store.lexical_engine,
            eval_query=eval_query,
        )

    @app.post("/api/benchmarks/run", response_model=BenchmarkSuiteResponse)
    async def run_benchmark_suite(
        body: SuiteRunRequest,
        request: Request,
        workspace_id: str = Depends(get_workspace),
    ) -> BenchmarkSuiteResponse:
        await _require_collection(workspace_id, body.collection_id)
        queries = await store.list_eval_queries(workspace_id, body.collection_id)
        if not queries:
            raise HTTPException(status_code=422, detail="Collection has no evaluation queries.")

        if body.reranker_mode != "deterministic" and (
            (body.reranker_mode == "cohere" and cfg.cohere_api_key)
            or (body.reranker_mode == "gemini" and cfg.gemini_api_key)
        ):
            await _check_external_limit(request, "rerank_suite")

        pairs = []
        for q in queries:
            rows = await store.get_chunks(workspace_id, body.collection_id, query_text=q.query_text)
            pairs.append((q, rows))

        result = await execute_suite_benchmark(
            query_rows_pairs=pairs,
            request=body,
            settings=cfg,
            storage_backend=store.backend_name,
            lexical_engine=store.lexical_engine,
        )

        summary = {
            sid: {
                "recall_at_1": agg.recall_at_1,
                "recall_at_3": agg.recall_at_3,
                "recall_at_5": agg.recall_at_5,
                "mrr": agg.mrr,
                "ndcg_at_5": agg.ndcg_at_5,
                "median_latency_ms": agg.median_latency_ms,
            }
            for sid, agg in result.aggregates.items()
        }
        summary["avg_token_savings_pct"] = result.avg_token_savings_pct

        await store.save_run(
            workspace_id=workspace_id,
            run_id=result.run_id,
            collection_id=result.collection_id,
            k_cutoff=result.k_cutoff,
            candidate_pool=result.candidate_pool,
            rrf_k=result.rrf_k,
            w_vec=result.w_vec,
            w_lex=result.w_lex,
            reranker_mode=result.active_reranker_mode,
            query_count=result.query_count,
            metrics_summary=summary,
        )
        return result

    @app.get("/api/benchmarks/runs", response_model=list[SavedRunItem])
    async def list_benchmark_runs(
        collection_id: str | None = Query(default=None),
        limit: int = Query(default=20, ge=1, le=100),
        workspace_id: str = Depends(get_workspace),
    ) -> list[SavedRunItem]:
        return await store.list_runs(workspace_id, collection_id=collection_id, limit=limit)

    return app


app = create_app()
