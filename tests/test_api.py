"""Integration tests for FastAPI REST endpoints and workspace isolation."""

from __future__ import annotations

from fastapi.testclient import TestClient

from reranklab.config import Settings
from reranklab.server import create_app
from reranklab.storage import SQLiteStorage


def _build_client(tmp_path) -> TestClient:
    db_file = str(tmp_path / "test_reranklab.db")
    settings = Settings(
        env="test",
        storage_mode="sqlite",
        sqlite_path=db_file,
        supabase_url="",
        supabase_anon_key="",
        cohere_api_key="",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        ip_salt="test-salt",
        allowed_origins=("http://localhost:3000",),
    )
    app = create_app(settings=settings, storage=SQLiteStorage(db_file))
    return TestClient(app)


def test_health_and_collections(tmp_path) -> None:
    client = _build_client(tmp_path)
    r = client.get("/api/health")
    assert r.status_code == 200
    assert r.headers["x-content-type-options"] == "nosniff"
    body = r.json()
    assert body["status"] == "ok"
    assert body["storage_backend"] == "sqlite_wal"
    assert "deterministic" in body["available_rerankers"]

    cols = client.get("/api/collections")
    assert cols.status_code == 200
    items = cols.json()
    assert len(items) == 3
    ids = {c["id"] for c in items}
    assert "cloud-sla-runbooks" in ids


def test_compare_and_validation_guards(tmp_path) -> None:
    client = _build_client(tmp_path)
    # Zero weights rejected with 422
    bad = client.post(
        "/api/compare",
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "TIER-B SLA penalty",
            "w_vec": 0.0,
            "w_lex": 0.0,
        },
    )
    assert bad.status_code == 422

    # Valid compare request with seeded eval query ID
    ok = client.post(
        "/api/compare",
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "What happens to TIER-B latency SLA if monthly overage hits 15%?",
            "eval_query_id": "q_sla_1",
            "k_cutoff": 5,
            "candidate_pool": 15,
            "rrf_k": 60,
            "w_vec": 1.0,
            "w_lex": 1.0,
            "reranker_mode": "deterministic",
        },
    )
    assert ok.status_code == 200
    data = ok.json()
    assert data["has_ground_truth"] is True
    assert set(data["strategies"].keys()) == {"dense", "bm25", "hybrid_rrf", "contextual_rerank"}
    assert data["token_efficiency"]["savings_pct"] > 0.0


def test_benchmark_suite_run_and_history_isolation(tmp_path) -> None:
    client = _build_client(tmp_path)
    ws_a = {"X-Workspace-Id": "ws_alpha_12345"}
    ws_b = {"X-Workspace-Id": "ws_bravo_67890"}

    run = client.post(
        "/api/benchmarks/run",
        headers=ws_a,
        json={"collection_id": "eu-compliance-billing", "k_cutoff": 5, "candidate_pool": 15},
    )
    assert run.status_code == 200
    run_body = run.json()
    assert run_body["query_count"] == 6

    runs_a = client.get("/api/benchmarks/runs", headers=ws_a).json()
    runs_b = client.get("/api/benchmarks/runs", headers=ws_b).json()
    assert len(runs_a) == 1
    assert len(runs_b) == 0


def test_corpus_ingest_query_crud_and_isolation(tmp_path) -> None:
    client = _build_client(tmp_path)
    ws_a = {"X-Workspace-Id": "ws_alpha_12345"}
    ws_b = {"X-Workspace-Id": "ws_bravo_67890"}

    ingest = client.post(
        "/api/corpus/ingest",
        headers=ws_a,
        json={
            "collection_id": "cloud-sla-runbooks",
            "doc_title": "Storage Failover Addendum",
            "content": (
                "# Storage Failover Addendum\n"
                "## ZFS Pool Recovery\n"
                "When ERR_ZFS_904 appears on backup nodes, drain replication queues within 20 minutes before resilvering.\n"
            ),
            "use_llm_context": False,
        },
    )
    assert ingest.status_code == 201
    ing_body = ingest.json()
    doc_id = ing_body["doc_id"]
    chunk_id = ing_body["chunks"][0]["id"]
    assert "ERR_ZFS_904" in ing_body["chunks"][0]["entities"]

    # Workspace B cannot see Workspace A's uploaded chunk
    chunks_a = {c["id"] for c in client.get("/api/collections/cloud-sla-runbooks/chunks", headers=ws_a).json()}
    chunks_b = {c["id"] for c in client.get("/api/collections/cloud-sla-runbooks/chunks", headers=ws_b).json()}
    assert chunk_id in chunks_a
    assert chunk_id not in chunks_b

    # Register custom eval query referencing new chunk
    q_res = client.post(
        "/api/queries",
        headers=ws_a,
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "How fast should ERR_ZFS_904 replication queues be drained?",
            "failure_mode": "exact_identifier",
            "expected_chunk_ids": [chunk_id],
            "graded_relevance": {chunk_id: 2},
            "notes": "Custom smoke test query.",
        },
    )
    assert q_res.status_code == 201
    query_id = q_res.json()["id"]

    # Invalid chunk ID fails with 422
    bad_q = client.post(
        "/api/queries",
        headers=ws_a,
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "Bad chunk test",
            "expected_chunk_ids": ["nonexistent_chunk_id"],
        },
    )
    assert bad_q.status_code == 422

    # Cleanup
    assert client.delete(f"/api/queries/{query_id}", headers=ws_a).status_code == 200
    assert client.delete(f"/api/corpus/cloud-sla-runbooks/{doc_id}", headers=ws_a).status_code == 200


def test_delete_document_cleans_dangling_eval_queries(tmp_path) -> None:
    client = _build_client(tmp_path)
    ws = {"X-Workspace-Id": "ws_cleanup_9999"}

    ingest = client.post(
        "/api/corpus/ingest",
        headers=ws,
        json={
            "collection_id": "cloud-sla-runbooks",
            "doc_title": "Temp Cleanup Policy",
            "content": (
                "# Temp Cleanup Policy\n"
                "## Node Drain\n"
                "When ERR_DRN_501 occurs, wait 180 seconds before detaching the volume.\n"
            ),
            "use_llm_context": False,
        },
    )
    assert ingest.status_code == 201
    doc_id = ingest.json()["doc_id"]
    custom_cid = ingest.json()["chunks"][0]["id"]

    # Query 1 references ONLY the custom chunk -> should be deleted automatically
    q_only = client.post(
        "/api/queries",
        headers=ws,
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "Only custom chunk query for ERR_DRN_501",
            "expected_chunk_ids": [custom_cid],
        },
    )
    assert q_only.status_code == 201
    q_only_id = q_only.json()["id"]

    # Query 2 references custom chunk + seeded chunk -> should be pruned to seeded chunk
    q_mixed = client.post(
        "/api/queries",
        headers=ws,
        json={
            "collection_id": "cloud-sla-runbooks",
            "query_text": "Mixed chunk query for ERR_DRN_501",
            "expected_chunk_ids": [custom_cid, "sla_01"],
            "graded_relevance": {custom_cid: 2, "sla_01": 1},
        },
    )
    assert q_mixed.status_code == 201
    q_mixed_id = q_mixed.json()["id"]

    del_res = client.delete(f"/api/corpus/cloud-sla-runbooks/{doc_id}", headers=ws)
    assert del_res.status_code == 200
    body = del_res.json()
    assert body["deleted_chunks"] == 1
    assert body["queries_removed"] == 1
    assert body["queries_updated"] == 1

    remaining = client.get("/api/collections/cloud-sla-runbooks/queries", headers=ws).json()
    by_id = {q["id"]: q for q in remaining}
    assert q_only_id not in by_id
    assert q_mixed_id in by_id
    assert by_id[q_mixed_id]["expected_chunk_ids"] == ["sla_01"]
    assert by_id[q_mixed_id]["graded_relevance"] == {"sla_01": 1}


def test_benchmark_suite_dynamic_k_and_token_overhead(tmp_path) -> None:
    client = _build_client(tmp_path)
    res = client.post(
        "/api/benchmarks/run",
        json={"collection_id": "eu-compliance-billing", "k_cutoff": 3, "candidate_pool": 12},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["k_cutoff"] == 3
    assert data["avg_contextual_savings_pct"] < data["avg_token_savings_pct"]
    assert data["db_latency_ms"] >= 0.0
    for row in data["per_query"]:
        assert row["rank_status"] in {"improved", "dropped", "same", "recovered", "missed"}
        assert "ctx_rerank_ndcg_at_k" in row
        assert "contextual_savings_pct" in row


def test_supabase_storage_uses_atomic_update_rpc_and_reuses_client() -> None:
    import asyncio

    from reranklab.storage import SupabaseStorage

    settings = Settings(
        env="test",
        storage_mode="supabase",
        sqlite_path=":memory:",
        supabase_url="https://example.supabase.co",
        supabase_anon_key="anon-test",
        cohere_api_key="",
        gemini_api_key="",
        gemini_model="gemini-2.5-flash",
        ip_salt="test-salt",
        allowed_origins=("http://localhost:3000",),
    )
    store = SupabaseStorage(settings)
    calls: list[tuple[str, dict[str, object]]] = []

    class _FakeResp:
        status_code = 200
        text = "1"

        def json(self) -> int:
            return 1

    class _FakeClient:
        def __init__(self) -> None:
            self.is_closed = False

        async def post(self, url: str, headers=None, json=None):
            calls.append((url, json))
            return _FakeResp()

        async def aclose(self) -> None:
            self.is_closed = True

    fake = _FakeClient()
    store._client = fake  # type: ignore[assignment]

    async def _run() -> None:
        await store.update_eval_query_ground_truth(
            "ws_test_1234",
            "cloud-sla-runbooks",
            "q_123",
            ["sla_01"],
            {"sla_01": 2},
        )
        # Same client reused across calls
        assert store._get_client() is fake
        await store.aclose()
        assert fake.is_closed is True

    asyncio.run(_run())
    assert len(calls) == 1
    assert calls[0][0].endswith("/rest/v1/rpc/reranklab_update_query_ground_truth")
    assert calls[0][1]["p_expected_chunk_ids"] == ["sla_01"]
