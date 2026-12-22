import type {
  BenchmarkSuiteResponse,
  ChunkItem,
  CollectionSummary,
  CompareResponse,
  EvalQueryItem,
  HealthResponse,
  IngestDocumentResponse,
  RerankerMode,
  SavedRunItem,
} from "./types";

const WORKSPACE_KEY = "reranklab_workspace_id";

export function getWorkspaceId(): string {
  if (typeof window === "undefined") return "ws_ssr_default";
  try {
    const existing = window.localStorage.getItem(WORKSPACE_KEY);
    if (existing && /^[a-zA-Z0-9_-]{8,64}$/.test(existing)) {
      return existing;
    }
    const bytes = new Uint8Array(8);
    window.crypto.getRandomValues(bytes);
    const hex = Array.from(bytes, (b) => b.toString(16).padStart(2, "0")).join("");
    const created = `ws_${hex}`;
    window.localStorage.setItem(WORKSPACE_KEY, created);
    return created;
  } catch {
    return "ws_default_local";
  }
}

async function apiRequest<T>(path: string, init?: RequestInit): Promise<T> {
  const headers = new Headers(init?.headers);
  if (!headers.has("Content-Type") && init?.body) {
    headers.set("Content-Type", "application/json");
  }
  headers.set("X-Workspace-Id", getWorkspaceId());

  const res = await fetch(path, {
    ...init,
    headers,
    cache: "no-store",
  });
  if (!res.ok) {
    let message = `Request failed (${res.status}).`;
    try {
      const payload = (await res.json()) as { detail?: unknown };
      if (typeof payload.detail === "string" && payload.detail.trim()) {
        message = payload.detail;
      }
    } catch {
      // Keep fallback message
    }
    throw new Error(message);
  }
  return (await res.json()) as T;
}

export function fetchHealth(): Promise<HealthResponse> {
  return apiRequest<HealthResponse>("/api/health");
}

export function fetchCollections(): Promise<CollectionSummary[]> {
  return apiRequest<CollectionSummary[]>("/api/collections");
}

export function fetchChunks(collectionId: string): Promise<ChunkItem[]> {
  return apiRequest<ChunkItem[]>(`/api/collections/${encodeURIComponent(collectionId)}/chunks`);
}

export function fetchQueries(
  collectionId: string,
  signal?: AbortSignal,
): Promise<EvalQueryItem[]> {
  return apiRequest<EvalQueryItem[]>(
    `/api/collections/${encodeURIComponent(collectionId)}/queries`,
    { signal },
  );
}

export function runCompare(
  payload: {
    collection_id: string;
    query_text: string;
    eval_query_id?: string | null;
    k_cutoff: number;
    candidate_pool: number;
    rrf_k: number;
    w_vec: number;
    w_lex: number;
    reranker_mode: RerankerMode;
  },
  signal?: AbortSignal,
): Promise<CompareResponse> {
  return apiRequest<CompareResponse>("/api/compare", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function runBenchmarkSuite(
  payload: {
    collection_id: string;
    k_cutoff: number;
    candidate_pool: number;
    rrf_k: number;
    w_vec: number;
    w_lex: number;
    reranker_mode: RerankerMode;
  },
  signal?: AbortSignal,
): Promise<BenchmarkSuiteResponse> {
  return apiRequest<BenchmarkSuiteResponse>("/api/benchmarks/run", {
    method: "POST",
    body: JSON.stringify(payload),
    signal,
  });
}

export function isAbortError(err: unknown): boolean {
  return (
    (err instanceof DOMException && err.name === "AbortError") ||
    (err instanceof Error && err.name === "AbortError")
  );
}

export function fetchBenchmarkRuns(collectionId?: string): Promise<SavedRunItem[]> {
  const qs = collectionId ? `?collection_id=${encodeURIComponent(collectionId)}` : "";
  return apiRequest<SavedRunItem[]>(`/api/benchmarks/runs${qs}`);
}

export function ingestDocument(payload: {
  collection_id: string;
  doc_title: string;
  content: string;
  use_llm_context: boolean;
}): Promise<IngestDocumentResponse> {
  return apiRequest<IngestDocumentResponse>("/api/corpus/ingest", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteDocument(
  collectionId: string,
  docId: string,
): Promise<{ deleted_chunks: number; queries_updated: number; queries_removed: number }> {
  return apiRequest<{ deleted_chunks: number; queries_updated: number; queries_removed: number }>(
    `/api/corpus/${encodeURIComponent(collectionId)}/${encodeURIComponent(docId)}`,
    { method: "DELETE" },
  );
}

export function createEvalQuery(payload: {
  collection_id: string;
  query_text: string;
  failure_mode: string;
  expected_chunk_ids: string[];
  graded_relevance: Record<string, number>;
  notes: string;
}): Promise<EvalQueryItem> {
  return apiRequest<EvalQueryItem>("/api/queries", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function deleteEvalQuery(queryId: string): Promise<{ deleted: number }> {
  return apiRequest<{ deleted: number }>(`/api/queries/${encodeURIComponent(queryId)}`, {
    method: "DELETE",
  });
}

export function formatFailureModeLabel(mode: string | null): string {
  switch (mode) {
    case "contextless_chunk":
      return "Contextless chunk";
    case "exact_identifier":
      return "Exact identifier";
    case "pronoun_orphan":
      return "Pronoun orphan";
    case "semantic_paraphrase":
      return "Semantic paraphrase";
    case "custom":
      return "Custom query";
    default:
      return mode ? mode.replace(/_/g, " ") : "Free-text query";
  }
}

export function formatMetric(value: number | null | undefined, digits = 3): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return value.toFixed(digits);
}

export function formatPercent(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "N/A";
  return `${(value * 100).toFixed(1)}%`;
}

/**
 * Produce a short, unique chip label for evaluation queries so multiple queries
 * sharing the same failure mode remain distinguishable without hovering.
 */
export function formatQueryShortLabel(query: EvalQueryItem, index: number): string {
  const codeMatch = query.query_text.match(
    /\b(?:[A-Z]{2,}[_-][A-Z0-9][A-Z0-9_-]*|X-[A-Za-z][A-Za-z0-9-]+|Art\.\s*\d+|v\d+\.\d+)\b/,
  );
  if (codeMatch) {
    return `Q${index + 1} · ${codeMatch[0].replace(/\s+/g, " ")}`;
  }
  const stop = new Set(["what", "how", "when", "where", "which", "does", "should", "many", "long", "rule", "with", "that", "from", "into"]);
  const keyword = query.query_text
    .replace(/[^a-zA-Z0-9\s]/g, " ")
    .split(/\s+/)
    .find((w) => w.length >= 4 && !stop.has(w.toLowerCase()));
  if (keyword) {
    return `Q${index + 1} · ${keyword}`;
  }
  return `Q${index + 1} · ${formatFailureModeLabel(query.failure_mode)}`;
}

/**
 * Escape CSV cell values and neutralize spreadsheet formula injection prefixes.
 */
export function escapeCsvCell(value: string | number | null | undefined): string {
  let s = value === null || value === undefined ? "" : String(value);
  if (/^[=+\-@\t\r]/.test(s)) {
    s = `'${s}`;
  }
  if (/[",\n\r]/.test(s)) {
    return `"${s.replace(/"/g, '""')}"`;
  }
  return s;
}
