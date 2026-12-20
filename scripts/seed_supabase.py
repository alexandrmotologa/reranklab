"""Seed isolated reranklab_* tables in Supabase Postgres using a service-role key or DB URL.

Usage:
    export SUPABASE_URL="https://your-project-ref.supabase.co"
    export SUPABASE_SERVICE_ROLE_KEY="your-service-role-key"
    python scripts/seed_supabase.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from reranklab.embeddings import format_pgvector  # noqa: E402
from reranklab.seed import SEED_COLLECTIONS, SEED_EVAL_QUERIES, build_seeded_chunks  # noqa: E402


def main() -> int:
    base_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    service_key = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "").strip()
    if not base_url or not service_key:
        print("Set SUPABASE_URL and SUPABASE_SERVICE_ROLE_KEY before running this script.", file=sys.stderr)
        return 1

    headers = {
        "apikey": service_key,
        "Authorization": f"Bearer {service_key}",
        "Content-Type": "application/json",
        "Prefer": "resolution=ignore-duplicates,return=minimal",
    }

    with httpx.Client(timeout=30.0) as client:
        col_rows = [
            {
                "id": c.id,
                "workspace_id": None,
                "name": c.name,
                "description": c.description,
                "domain": c.domain,
                "is_seeded": True,
            }
            for c in SEED_COLLECTIONS
        ]
        r = client.post(f"{base_url}/rest/v1/reranklab_collections", headers=headers, json=col_rows)
        r.raise_for_status()
        print(f"Seeded {len(col_rows)} collections.")

        chunk_rows = [
            {
                "id": row["id"],
                "collection_id": row["collection_id"],
                "workspace_id": None,
                "doc_id": row["doc_id"],
                "doc_title": row["doc_title"],
                "section_path": row["section_path"],
                "raw_text": row["raw_text"],
                "context_prefix": row["context_prefix"],
                "enriched_text": row["enriched_text"],
                "entities": row["entities"],
                "token_count": int(row["token_count"]),  # type: ignore[arg-type]
                "embedding_raw": format_pgvector(list(row["embedding_raw"])),  # type: ignore[arg-type]
                "embedding_ctx": format_pgvector(list(row["embedding_ctx"])),  # type: ignore[arg-type]
                "is_seeded": True,
            }
            for row in build_seeded_chunks()
        ]
        for start in range(0, len(chunk_rows), 20):
            batch = chunk_rows[start : start + 20]
            rc = client.post(f"{base_url}/rest/v1/reranklab_chunks", headers=headers, json=batch)
            rc.raise_for_status()
        print(f"Seeded {len(chunk_rows)} contextualized chunks.")

        query_rows = [
            {
                "id": q.id,
                "collection_id": q.collection_id,
                "workspace_id": None,
                "query_text": q.query_text,
                "failure_mode": q.failure_mode,
                "expected_chunk_ids": list(q.expected_chunk_ids),
                "graded_relevance": q.graded_relevance,
                "notes": q.notes,
                "is_seeded": True,
            }
            for q in SEED_EVAL_QUERIES
        ]
        rq = client.post(f"{base_url}/rest/v1/reranklab_eval_queries", headers=headers, json=query_rows)
        rq.raise_for_status()
        print(f"Seeded {len(query_rows)} evaluation queries.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
