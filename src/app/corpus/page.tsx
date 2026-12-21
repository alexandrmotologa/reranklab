"use client";

import Link from "next/link";
import { useCallback, useEffect, useState } from "react";
import {
  ArrowSquareOut,
  CheckCircle,
  MagnifyingGlass,
  Plus,
  Trash,
  UploadSimple,
  WarningCircle,
} from "@phosphor-icons/react";
import {
  createEvalQuery,
  deleteDocument,
  deleteEvalQuery,
  fetchChunks,
  fetchCollections,
  fetchQueries,
  formatFailureModeLabel,
  ingestDocument,
} from "@/lib/api";
import type { ChunkItem, CollectionSummary, EvalQueryItem } from "@/lib/types";

const MAX_FILE_BYTES = 2_000_000;
const MAX_DOC_CHARS = 30_000;

export default function CorpusPage() {
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [selectedCollection, setSelectedCollection] = useState<string>("");
  const [chunks, setChunks] = useState<ChunkItem[]>([]);
  const [queries, setQueries] = useState<EvalQueryItem[]>([]);
  const [loading, setLoading] = useState<boolean>(true);
  const [chunkFilter, setChunkFilter] = useState<string>("");
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  // Document ingestion form
  const [docTitle, setDocTitle] = useState<string>("");
  const [docContent, setDocContent] = useState<string>("");
  const [useLlmContext, setUseLlmContext] = useState<boolean>(false);
  const [ingesting, setIngesting] = useState<boolean>(false);

  // Custom evaluation query form
  const [qText, setQText] = useState<string>("");
  const [qMode, setQMode] = useState<string>("contextless_chunk");
  const [qNotes, setQNotes] = useState<string>("");
  const [selectedChunkIds, setSelectedChunkIds] = useState<Record<string, number>>({});
  const [savingQuery, setSavingQuery] = useState<boolean>(false);

  const loadCollectionData = useCallback(async (colId: string) => {
    setLoading(true);
    setError(null);
    try {
      const [chunkList, queryList] = await Promise.all([
        fetchChunks(colId),
        fetchQueries(colId),
      ]);
      setChunks(chunkList);
      setQueries(queryList);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load corpus data.");
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    let active = true;
    fetchCollections()
      .then((cols) => {
        if (!active) return;
        setCollections(cols);
        const preferred = cols.find((c) => c.id === "eu-compliance-billing") ?? cols[0];
        if (preferred) setSelectedCollection(preferred.id);
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Failed to load collections.");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedCollection) return;
    setSelectedChunkIds({});
    void loadCollectionData(selectedCollection);
  }, [selectedCollection, loadCollectionData]);

  const handleFileUpload = async (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;
    if (file.size > MAX_FILE_BYTES) {
      setError("File exceeds the 2 MB upload limit.");
      return;
    }
    const text = await file.text();
    if (text.length > MAX_DOC_CHARS) {
      setError("Document text exceeds the 30,000-character limit.");
      return;
    }
    setError(null);
    if (!docTitle.trim()) {
      setDocTitle(file.name.replace(/\.(md|txt)$/i, ""));
    }
    setDocContent(text);
  };

  const handleIngest = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedCollection || !docTitle.trim() || !docContent.trim()) return;
    setIngesting(true);
    setError(null);
    setNotice(null);
    try {
      const res = await ingestDocument({
        collection_id: selectedCollection,
        doc_title: docTitle.trim(),
        content: docContent.trim(),
        use_llm_context: useLlmContext,
      });
      setDocTitle("");
      setDocContent("");
      const fallbackNote = res.fallback_reason ? ` ${res.fallback_reason}` : "";
      setNotice(
        `Ingested "${res.doc_title}" into ${res.chunks_created} contextualized chunk(s) (${res.contextualizer_mode}).${fallbackNote}`,
      );
      await loadCollectionData(selectedCollection);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Ingestion failed.");
    } finally {
      setIngesting(false);
    }
  };

  const handleDeleteDoc = async (docId: string, title: string) => {
    setError(null);
    setNotice(null);
    try {
      const res = await deleteDocument(selectedCollection, docId);
      const cleanupParts: string[] = [];
      if (res.queries_updated > 0) cleanupParts.push(`${res.queries_updated} query updated`);
      if (res.queries_removed > 0) cleanupParts.push(`${res.queries_removed} query removed`);
      const extra = cleanupParts.length > 0 ? ` (${cleanupParts.join(", ")})` : "";
      setNotice(`Removed "${title}" (${res.deleted_chunks} chunks)${extra}.`);
      await loadCollectionData(selectedCollection);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to remove document.");
    }
  };

  const toggleChunkGrade = (chunkId: string, grade: number) => {
    setSelectedChunkIds((prev) => {
      const next = { ...prev };
      if (grade === 0) {
        delete next[chunkId];
      } else {
        next[chunkId] = grade;
      }
      return next;
    });
  };

  const handleCreateQuery = async (e: React.FormEvent) => {
    e.preventDefault();
    const expectedIds = Object.keys(selectedChunkIds);
    if (expectedIds.length === 0) {
      setError("Select at least one relevant chunk below before registering a query.");
      return;
    }
    setSavingQuery(true);
    setError(null);
    setNotice(null);
    try {
      await createEvalQuery({
        collection_id: selectedCollection,
        query_text: qText.trim(),
        failure_mode: qMode,
        expected_chunk_ids: expectedIds,
        graded_relevance: selectedChunkIds,
        notes: qNotes.trim(),
      });
      setQText("");
      setQNotes("");
      setSelectedChunkIds({});
      setNotice("Evaluation query registered. It is now available in Comparator and Benchmarks.");
      await loadCollectionData(selectedCollection);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to create evaluation query.");
    } finally {
      setSavingQuery(false);
    }
  };

  const handleDeleteQuery = async (queryId: string) => {
    setError(null);
    setNotice(null);
    try {
      await deleteEvalQuery(queryId);
      setNotice("Deleted custom evaluation query.");
      await loadCollectionData(selectedCollection);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to delete query.");
    }
  };

  const customDocs = Array.from(
    chunks
      .filter((c) => !c.is_seeded)
      .reduce((map, ch) => {
        if (!map.has(ch.doc_id)) {
          map.set(ch.doc_id, { doc_id: ch.doc_id, doc_title: ch.doc_title, count: 0 });
        }
        map.get(ch.doc_id)!.count += 1;
        return map;
      }, new Map<string, { doc_id: string; doc_title: string; count: number }>())
      .values(),
  );

  const normalizedFilter = chunkFilter.trim().toLowerCase();
  const visibleChunks = normalizedFilter
    ? chunks.filter(
        (c) =>
          c.id.toLowerCase().includes(normalizedFilter) ||
          c.doc_title.toLowerCase().includes(normalizedFilter) ||
          c.section_path.toLowerCase().includes(normalizedFilter) ||
          c.raw_text.toLowerCase().includes(normalizedFilter) ||
          c.entities.some((ent) => ent.toLowerCase().includes(normalizedFilter)),
      )
    : chunks;

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="heading-fluid font-display font-bold text-[#0F172A]">
            Corpus &amp; Contextual Enrichment Inspector
          </h1>
          <p className="mt-1 max-w-3xl text-[14px] text-[#475569]">
            Upload Markdown or plain-text documents, compare raw vs contextualized chunks side by side, and register ground-truth evaluation queries.
          </p>
        </div>

        <div className="w-full sm:w-64">
          <label htmlFor="corpus-collection" className="mb-1 block text-[12px] font-medium text-[#334155]">
            Collection
          </label>
          <select
            id="corpus-collection"
            value={selectedCollection}
            onChange={(e) => setSelectedCollection(e.target.value)}
            className="h-9 w-full rounded-md border border-[#64748B] bg-white px-2.5 text-[13px] text-[#0F172A]"
          >
            {collections.map((c) => (
              <option key={c.id} value={c.id}>
                {c.name}
              </option>
            ))}
          </select>
        </div>
      </div>

      {notice && (
        <div
          role="status"
          className="flex items-start gap-2 rounded-md border border-[#A7F3D0] bg-[#ECFDF5] px-3.5 py-2.5 text-[13px] text-[#065F46]"
        >
          <CheckCircle size={17} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>{notice}</span>
        </div>
      )}

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-[13px] text-[#991B1B]"
        >
          <WarningCircle size={17} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Forms Row */}
      <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <form
          onSubmit={handleIngest}
          className="rounded-lg border border-[#E2E8F0] bg-white p-4 space-y-3"
        >
          <div className="flex items-center justify-between gap-2">
            <h2 className="font-display text-[15px] font-semibold text-[#0F172A]">
              Ingest Document
            </h2>
            <label className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-[#F8FAFC] px-2.5 py-1 text-[12px] font-medium text-[#0F172A] hover:bg-[#F1F5F9]">
              <UploadSimple size={14} aria-hidden="true" />
              Upload .md / .txt
              <input
                type="file"
                accept=".md,.txt,text/markdown,text/plain"
                onChange={(e) => void handleFileUpload(e)}
                className="sr-only"
              />
            </label>
          </div>

          <div>
            <label htmlFor="doc-title" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Document title
            </label>
            <input
              id="doc-title"
              type="text"
              required
              minLength={2}
              maxLength={140}
              value={docTitle}
              onChange={(e) => setDocTitle(e.target.value)}
              placeholder="e.g. Regional Failover Addendum v2.1"
              className="h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="doc-content" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Markdown or plain text ({docContent.length.toLocaleString()} / 30,000 chars)
            </label>
            <textarea
              id="doc-content"
              required
              minLength={20}
              maxLength={MAX_DOC_CHARS}
              rows={5}
              value={docContent}
              onChange={(e) => setDocContent(e.target.value)}
              placeholder={"# Title\n## Section\nPaste technical documentation or clauses here..."}
              className="font-mono-data w-full rounded-md border border-[#64748B] p-2.5 text-[12px] text-[#0F172A]"
            />
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2">
            <label className="inline-flex cursor-pointer items-center gap-2 text-[12px] text-[#334155]">
              <input
                type="checkbox"
                checked={useLlmContext}
                onChange={(e) => setUseLlmContext(e.target.checked)}
                className="h-4 w-4 rounded border-[#CBD5E1]"
              />
              Use external LLM contextualizer (fallback if no key)
            </label>
            <button
              type="submit"
              disabled={ingesting || !docTitle.trim() || docContent.trim().length < 20}
              className="nowrap-ctrl inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-md bg-[#1D4ED8] px-3.5 text-[13px] font-semibold text-white hover:bg-[#1E40AF] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Plus size={14} weight="bold" aria-hidden="true" />
              {ingesting ? "Ingesting..." : "Ingest & Enrich"}
            </button>
          </div>
        </form>

        <form
          onSubmit={handleCreateQuery}
          className="rounded-lg border border-[#E2E8F0] bg-white p-4 space-y-3"
        >
          <h2 className="font-display text-[15px] font-semibold text-[#0F172A]">
            Register Evaluation Query
          </h2>

          <div>
            <label htmlFor="eval-q-text" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Query text
            </label>
            <input
              id="eval-q-text"
              type="text"
              required
              minLength={3}
              maxLength={500}
              value={qText}
              onChange={(e) => setQText(e.target.value)}
              placeholder="Question testing exact IDs or implicit document context"
              className="h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2">
            <div>
              <label htmlFor="eval-q-mode" className="mb-1 block text-[12px] font-medium text-[#334155]">
                Failure mode
              </label>
              <select
                id="eval-q-mode"
                value={qMode}
                onChange={(e) => setQMode(e.target.value)}
                className="h-9 w-full rounded-md border border-[#64748B] bg-white px-2 text-[13px] text-[#0F172A]"
              >
                <option value="contextless_chunk">Contextless chunk</option>
                <option value="exact_identifier">Exact identifier</option>
                <option value="pronoun_orphan">Pronoun orphan</option>
                <option value="semantic_paraphrase">Semantic paraphrase</option>
                <option value="custom">Custom</option>
              </select>
            </div>
            <div>
              <label htmlFor="eval-q-notes" className="mb-1 block text-[12px] font-medium text-[#334155]">
                Notes (optional)
              </label>
              <input
                id="eval-q-notes"
                type="text"
                maxLength={400}
                value={qNotes}
                onChange={(e) => setQNotes(e.target.value)}
                placeholder="Why this query is difficult"
                className="h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
              />
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-between gap-2 pt-1">
            <span className="font-mono-data text-[12px] text-[#475569]">
              Selected ground-truth chunks: {Object.keys(selectedChunkIds).length}
            </span>
            <button
              type="submit"
              disabled={savingQuery || !qText.trim() || Object.keys(selectedChunkIds).length === 0}
              className="nowrap-ctrl inline-flex h-9 cursor-pointer items-center gap-1.5 rounded-md bg-[#0F172A] px-3.5 text-[13px] font-semibold text-white hover:bg-[#1E293B] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {savingQuery ? "Saving..." : "Save Eval Query"}
            </button>
          </div>

          {queries.some((q) => !q.is_seeded) && (
            <div className="border-t border-[#E2E8F0] pt-2.5">
              <div className="mb-1.5 text-[11px] font-semibold uppercase tracking-wide text-[#475569]">
                Custom queries in this workspace
              </div>
              <ul className="space-y-1.5">
                {queries
                  .filter((q) => !q.is_seeded)
                  .map((q) => (
                    <li
                      key={q.id}
                      className="flex items-center justify-between gap-2 rounded bg-[#F8FAFC] px-2.5 py-1.5 text-[12px]"
                    >
                      <span className="min-w-0 truncate text-[#0F172A]">
                        {q.query_text}{" "}
                        <span className="text-[#475569]">
                          ({formatFailureModeLabel(q.failure_mode)})
                        </span>
                      </span>
                      <div className="flex shrink-0 items-center gap-1">
                        <Link
                          href={`/?collection=${encodeURIComponent(selectedCollection)}&q=${encodeURIComponent(q.query_text)}`}
                          className="nowrap-ctrl inline-flex items-center gap-1 rounded px-1.5 py-1 text-[11px] font-medium text-[#1D4ED8] hover:bg-[#EFF6FF]"
                          title="Open this query in the Comparator"
                        >
                          <ArrowSquareOut size={13} aria-hidden="true" />
                          Test
                        </Link>
                        <button
                          type="button"
                          onClick={() => void handleDeleteQuery(q.id)}
                          className="nowrap-ctrl cursor-pointer rounded p-1 text-[#B91C1C] hover:bg-[#FEF2F2]"
                          aria-label={`Delete query ${q.query_text}`}
                        >
                          <Trash size={14} aria-hidden="true" />
                        </button>
                      </div>
                    </li>
                  ))}
              </ul>
            </div>
          )}
        </form>
      </div>

      {/* Custom Documents Quick Delete Strip */}
      {customDocs.length > 0 && (
        <div className="flex flex-wrap items-center gap-2 rounded-lg border border-[#E2E8F0] bg-white px-4 py-2.5">
          <span className="text-[12px] font-medium text-[#475569]">Uploaded docs:</span>
          {customDocs.map((doc) => (
            <span
              key={doc.doc_id}
              className="nowrap-ctrl inline-flex items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-[#F8FAFC] px-2 py-1 text-[12px] text-[#0F172A]"
            >
              {doc.doc_title} ({doc.count})
              <button
                type="button"
                onClick={() => void handleDeleteDoc(doc.doc_id, doc.doc_title)}
                className="cursor-pointer text-[#B91C1C] hover:text-[#991B1B]"
                aria-label={`Delete document ${doc.doc_title}`}
              >
                <Trash size={13} aria-hidden="true" />
              </button>
            </span>
          ))}
        </div>
      )}

      {/* Raw vs Contextual Enriched Side-by-Side Diff List */}
      <div className="overflow-hidden rounded-lg border border-[#E2E8F0] bg-white">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E8F0] bg-[#F8FAFC] px-4 py-2.5">
          <div>
            <h2 className="font-display text-[14px] font-semibold text-[#0F172A]">
              Raw vs Contextualized Chunks ({visibleChunks.length}
              {visibleChunks.length !== chunks.length ? ` of ${chunks.length}` : ""})
            </h2>
            <p className="text-[11.5px] text-[#475569]">
              Assign relevance grade (Exact = 2, Partial = 1) to link chunks to a new eval query.
            </p>
          </div>
          <div className="relative w-full sm:w-64">
            <label htmlFor="chunk-filter" className="sr-only">
              Filter chunks
            </label>
            <MagnifyingGlass
              size={14}
              className="pointer-events-none absolute top-1/2 left-2.5 -translate-y-1/2 text-[#64748B]"
              aria-hidden="true"
            />
            <input
              id="chunk-filter"
              type="search"
              value={chunkFilter}
              onChange={(e) => setChunkFilter(e.target.value)}
              placeholder="Filter by ID, doc, entity..."
              className="h-8 w-full rounded-md border border-[#64748B] bg-white pr-2.5 pl-8 text-[12px] text-[#0F172A] placeholder:text-[#64748B]"
            />
          </div>
        </div>

        {loading ? (
          <div className="p-6 text-center text-[13px] text-[#475569]">Loading chunks...</div>
        ) : visibleChunks.length === 0 ? (
          <div className="p-6 text-center text-[13px] text-[#475569]">
            No chunks match &ldquo;{chunkFilter}&rdquo;.
          </div>
        ) : (
          <div className="divide-y divide-[#E2E8F0]">
            {visibleChunks.map((chunk) => {
              const currentGrade = selectedChunkIds[chunk.id] ?? 0;
              return (
                <div key={chunk.id} className="p-4">
                  <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
                    <div className="min-w-0">
                      <span className="font-mono-data mr-2 rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[11px] font-semibold text-[#0F172A]">
                        {chunk.id}
                      </span>
                      <span className="text-[13px] font-semibold text-[#0F172A]">
                        {chunk.doc_title}
                      </span>
                      <span className="ml-2 text-[12px] text-[#475569]">
                        {chunk.section_path}
                      </span>
                    </div>

                    <div className="flex items-center gap-1.5">
                      <span
                        className="font-mono-data mr-2 text-[11px] text-[#475569]"
                        title="Raw chunk tokens + contextual prefix tokens"
                      >
                        {chunk.token_count} + {chunk.context_prefix_tokens} ctx tok
                      </span>
                      <button
                        type="button"
                        onClick={() => toggleChunkGrade(chunk.id, currentGrade === 2 ? 0 : 2)}
                        className={`nowrap-ctrl cursor-pointer rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                          currentGrade === 2
                            ? "border-[#047857] bg-[#ECFDF5] text-[#047857]"
                            : "border-[#64748B] bg-white text-[#334155] hover:bg-[#F1F5F9]"
                        }`}
                      >
                        Exact (2)<span className="sr-only"> for {chunk.id}</span>
                      </button>
                      <button
                        type="button"
                        onClick={() => toggleChunkGrade(chunk.id, currentGrade === 1 ? 0 : 1)}
                        className={`nowrap-ctrl cursor-pointer rounded border px-2 py-0.5 text-[11px] font-medium transition-colors ${
                          currentGrade === 1
                            ? "border-[#B45309] bg-[#FFFBEB] text-[#92400E]"
                            : "border-[#64748B] bg-white text-[#334155] hover:bg-[#F1F5F9]"
                        }`}
                      >
                        Partial (1)<span className="sr-only"> for {chunk.id}</span>
                      </button>
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-3 md:grid-cols-2">
                    <div className="rounded-md border border-[#E2E8F0] bg-[#F8FAFC] p-3">
                      <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wide text-[#475569]">
                        Raw chunk text
                      </div>
                      <p className="text-[12.5px] leading-relaxed text-[#1E293B]">
                        {chunk.raw_text}
                      </p>
                    </div>

                    <div className="rounded-md border border-[#DDD6FE] bg-[#F5F3FF]/50 p-3">
                      <div className="mb-1 text-[10.5px] font-semibold uppercase tracking-wide text-[#5B21B6]">
                        Contextualized chunk (prefix + raw)
                      </div>
                      <p className="font-mono-data mb-1.5 text-[11px] leading-snug text-[#5B21B6]">
                        {chunk.context_prefix}
                      </p>
                      <p className="text-[12.5px] leading-relaxed text-[#1E293B]">
                        {chunk.raw_text}
                      </p>
                    </div>
                  </div>

                  {chunk.entities.length > 0 && (
                    <div className="mt-2 flex flex-wrap items-center gap-1.5">
                      <span className="text-[11px] text-[#475569]">Entities:</span>
                      {chunk.entities.map((ent) => (
                        <span
                          key={`${chunk.id}-${ent}`}
                          className="nowrap-ctrl font-mono-data rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[10.5px] text-[#334155]"
                        >
                          {ent}
                        </span>
                      ))}
                    </div>
                  )}
                </div>
              );
            })}
          </div>
        )}
      </div>
    </div>
  );
}
