"""Runtime configuration, bounds, and environment loading for reranklab."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass

EMBEDDING_DIM = 384
EMBEDDING_MODEL_ID = "reranklab-det-384-v1"

MAX_UPLOAD_BYTES = 2_000_000
MAX_DOC_CHARS = 30_000
MAX_WORKSPACE_CHUNKS = 150
MAX_QUERY_CHARS = 500
MAX_TITLE_CHARS = 140
MAX_NOTES_CHARS = 400

MIN_K_CUTOFF = 1
MAX_K_CUTOFF = 20
DEFAULT_K_CUTOFF = 5

MIN_CANDIDATE_POOL = 1
MAX_CANDIDATE_POOL = 40
DEFAULT_CANDIDATE_POOL = 20

MIN_RRF_K = 1
MAX_RRF_K = 200
DEFAULT_RRF_K = 60

MIN_WEIGHT = 0.0
MAX_WEIGHT = 2.0
DEFAULT_W_VEC = 1.0
DEFAULT_W_LEX = 1.0

WORKSPACE_ID_PATTERN = re.compile(r"^[a-zA-Z0-9_-]{8,64}$")
DEFAULT_WORKSPACE_ID = "ws_default_local"

RATE_LIMIT_EXTERNAL_PER_MIN = 15
RATE_LIMIT_WINDOW_SECONDS = 60

RERANK_WEIGHTS: dict[str, float] = {
    "exact_id_match": 0.28,
    "phrase_proximity": 0.20,
    "idf_coverage": 0.18,
    "section_alignment": 0.14,
    "contextual_dense": 0.12,
    "constraint_match": 0.08,
}


@dataclass(frozen=True)
class Settings:
    env: str
    storage_mode: str
    sqlite_path: str
    supabase_url: str
    supabase_anon_key: str
    cohere_api_key: str
    gemini_api_key: str
    gemini_model: str
    ip_salt: str
    allowed_origins: tuple[str, ...]

    @property
    def use_supabase(self) -> bool:
        return (
            self.storage_mode == "supabase"
            and bool(self.supabase_url)
            and bool(self.supabase_anon_key)
        )

    @property
    def external_rerank_available(self) -> tuple[str, ...]:
        modes: list[str] = ["deterministic"]
        if self.cohere_api_key:
            modes.append("cohere")
        if self.gemini_api_key:
            modes.append("gemini")
        return tuple(modes)


def load_settings() -> Settings:
    env = os.getenv("RERANKLAB_ENV", "development").strip().lower()
    raw_mode = os.getenv("RERANKLAB_STORAGE_MODE", "").strip().lower()
    supabase_url = os.getenv("SUPABASE_URL", "").strip().rstrip("/")
    supabase_anon_key = os.getenv("SUPABASE_ANON_KEY", "").strip()

    if not raw_mode:
        raw_mode = "supabase" if (supabase_url and supabase_anon_key) else "sqlite"

    raw_origins = os.getenv(
        "RERANKLAB_ALLOWED_ORIGINS",
        "http://localhost:3000,http://127.0.0.1:3000",
    )
    allowed = tuple(o.strip() for o in raw_origins.split(",") if o.strip())

    sqlite_default = "/tmp/reranklab.db" if os.getenv("VERCEL") == "1" else ".reranklab/reranklab.db"

    return Settings(
        env=env,
        storage_mode=raw_mode,
        sqlite_path=os.getenv("RERANKLAB_SQLITE_PATH", sqlite_default).strip(),
        supabase_url=supabase_url,
        supabase_anon_key=supabase_anon_key,
        cohere_api_key=os.getenv("COHERE_API_KEY", "").strip(),
        gemini_api_key=os.getenv("GEMINI_API_KEY", "").strip(),
        gemini_model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        ip_salt=os.getenv("RERANKLAB_IP_SALT", "reranklab-local-salt").strip(),
        allowed_origins=allowed,
    )


def validate_workspace_id(raw: str | None) -> str:
    candidate = (raw or "").strip()
    if candidate and WORKSPACE_ID_PATTERN.match(candidate):
        return candidate
    return DEFAULT_WORKSPACE_ID
