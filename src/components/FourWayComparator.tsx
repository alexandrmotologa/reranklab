"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import {
  CaretDown,
  CaretUp,
  MagnifyingGlass,
  SlidersHorizontal,
  WarningCircle,
} from "@phosphor-icons/react";
import {
  fetchCollections,
  fetchHealth,
  fetchQueries,
  formatFailureModeLabel,
  formatMetric,
  formatQueryShortLabel,
  isAbortError,
  runCompare,
} from "@/lib/api";
import type {
  CollectionSummary,
  CompareResponse,
  EvalQueryItem,
  RankedChunkHit,
  RerankBreakdown,
  RerankerMode,
  StrategyId,
  StrategyResult,
} from "@/lib/types";
import { STRATEGY_ORDER } from "@/lib/types";
import { RankLiftBadge } from "./RankLiftBadge";

const STRATEGY_DESCRIPTIONS: Record<StrategyId, string> = {
  dense: "Cosine similarity on raw chunk vector(384)",
  bm25: "Lexical term scoring on raw chunk text",
  hybrid_rrf: "Weighted Reciprocal Rank Fusion",
  contextual_rerank: "Enriched prefix + RRF pool + pairwise rerank",
};

const FEATURE_LABELS: {
  key: keyof Omit<
    RerankBreakdown,
    "weighted_total" | "external_score" | "external_omitted" | "has_query_identifiers" | "matched_terms"
  >;
  label: string;
  weight: string;
  weightValue: number;
}[] = [
  { key: "exact_id_match", label: "Exact ID", weight: "28%", weightValue: 0.28 },
  { key: "phrase_proximity", label: "Proximity", weight: "20%", weightValue: 0.20 },
  { key: "idf_coverage", label: "IDF cov.", weight: "18%", weightValue: 0.18 },
  { key: "section_alignment", label: "Section", weight: "14%", weightValue: 0.14 },
  { key: "contextual_dense", label: "Ctx dense", weight: "12%", weightValue: 0.12 },
  { key: "constraint_match", label: "Constraint", weight: "8%", weightValue: 0.08 },
];

export function FourWayComparator() {
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [selectedCollection, setSelectedCollection] = useState<string>("");
  const [queries, setQueries] = useState<EvalQueryItem[]>([]);
  const [selectedQueryId, setSelectedQueryId] = useState<string>("");
  const [queryText, setQueryText] = useState<string>("");
  const [availableRerankers, setAvailableRerankers] = useState<RerankerMode[]>(["deterministic"]);

  const [kCutoff, setKCutoff] = useState<number>(5);
  const [candidatePool, setCandidatePool] = useState<number>(15);
  const [rrfK, setRrfK] = useState<number>(60);
  const [wVec, setWVec] = useState<number>(1.0);
  const [wLex, setWLex] = useState<number>(1.0);
  const [rerankerMode, setRerankerMode] = useState<RerankerMode>("deterministic");
  const [showTuning, setShowTuning] = useState<boolean>(false);

  const [result, setResult] = useState<CompareResponse | null>(null);
  const [loading, setLoading] = useState<boolean>(false);
  const [bootLoading, setBootLoading] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [expandedHit, setExpandedHit] = useState<string | null>(null);
  const [pendingQueryOverride, setPendingQueryOverride] = useState<string | null>(null);
  const compareAbortRef = useRef<AbortController | null>(null);
  const queriesAbortRef = useRef<AbortController | null>(null);

  const executeCompareQuery = useCallback(
    async (opts: {
      collectionId: string;
      text: string;
      evalId: string | null;
      k: number;
      pool: number;
      kRrf: number;
      wv: number;
      wl: number;
      mode: RerankerMode;
    }) => {
      if (!opts.collectionId || !opts.text.trim()) return;
      if (opts.wv === 0 && opts.wl === 0) {
        setError("Set at least one RRF weight (vector or lexical) above 0.");
        return;
      }
      compareAbortRef.current?.abort();
      const controller = new AbortController();
      compareAbortRef.current = controller;

      setLoading(true);
      setError(null);
      try {
        const res = await runCompare(
          {
            collection_id: opts.collectionId,
            query_text: opts.text.trim(),
            eval_query_id: opts.evalId,
            k_cutoff: opts.k,
            candidate_pool: Math.max(opts.pool, opts.k),
            rrf_k: opts.kRrf,
            w_vec: opts.wv,
            w_lex: opts.wl,
            reranker_mode: opts.mode,
          },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setResult(res);
        }
      } catch (err) {
        if (!isAbortError(err)) {
          setError(err instanceof Error ? err.message : "Failed to run comparison.");
        }
      } finally {
        if (compareAbortRef.current === controller) {
          setLoading(false);
        }
      }
    },
    [],
  );

  useEffect(() => {
    return () => {
      compareAbortRef.current?.abort();
      queriesAbortRef.current?.abort();
    };
  }, []);

  // Initial load: collections + health
  useEffect(() => {
    let active = true;
    Promise.all([fetchCollections(), fetchHealth().catch(() => null)])
      .then(([cols, health]) => {
        if (!active) return;
        setCollections(cols);
        if (health) {
          setAvailableRerankers(health.available_rerankers);
        }
        const params =
          typeof window !== "undefined" ? new URLSearchParams(window.location.search) : null;
        const paramCol = params?.get("collection");
        const paramQuery = params?.get("q");
        if (paramQuery) {
          setPendingQueryOverride(paramQuery);
        }
        // Default to eu-compliance-billing so visitors immediately see a dramatic rank lift (+8)
        const preferred =
          (paramCol ? cols.find((c) => c.id === paramCol) : undefined) ??
          cols.find((c) => c.id === "eu-compliance-billing") ??
          cols[0];
        if (preferred) {
          setSelectedCollection(preferred.id);
        } else {
          setBootLoading(false);
        }
      })
      .catch((err) => {
        if (!active) return;
        setError(err instanceof Error ? err.message : "Could not load collections.");
        setBootLoading(false);
      });
    return () => {
      active = false;
    };
  }, []);

  // Load evaluation queries when collection changes and run the first one
  useEffect(() => {
    if (!selectedCollection) return;
    let active = true;
    queriesAbortRef.current?.abort();
    compareAbortRef.current?.abort();
    const qController = new AbortController();
    queriesAbortRef.current = qController;

    setBootLoading(true);
    fetchQueries(selectedCollection, qController.signal)
      .then(async (qList) => {
        if (!active || qController.signal.aborted) return;
        setQueries(qList);
        if (pendingQueryOverride) {
          const override = pendingQueryOverride;
          setPendingQueryOverride(null);
          const matched = qList.find((q) => q.query_text.trim() === override.trim());
          setSelectedQueryId(matched ? matched.id : "");
          setQueryText(override);
          await executeCompareQuery({
            collectionId: selectedCollection,
            text: override,
            evalId: matched ? matched.id : null,
            k: kCutoff,
            pool: candidatePool,
            kRrf: rrfK,
            wv: wVec,
            wl: wLex,
            mode: rerankerMode,
          });
          return;
        }
        const first = qList[0];
        if (first) {
          setSelectedQueryId(first.id);
          setQueryText(first.query_text);
          await executeCompareQuery({
            collectionId: selectedCollection,
            text: first.query_text,
            evalId: first.id,
            k: kCutoff,
            pool: candidatePool,
            kRrf: rrfK,
            wv: wVec,
            wl: wLex,
            mode: rerankerMode,
          });
        } else {
          setSelectedQueryId("");
          setQueryText("");
          setResult(null);
        }
      })
      .catch((err) => {
        if (active && !isAbortError(err)) {
          setError(err instanceof Error ? err.message : "Failed to load evaluation queries.");
        }
      })
      .finally(() => {
        if (active) setBootLoading(false);
      });
    return () => {
      active = false;
      qController.abort();
    };
    // Intentionally only trigger when collection changes; slider tweaks use the Run button
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedCollection]);

  const handleSelectEvalQuery = (qid: string) => {
    setSelectedQueryId(qid);
    const match = queries.find((q) => q.id === qid);
    if (!match) return;
    setQueryText(match.query_text);
    setExpandedHit(null);
    void executeCompareQuery({
      collectionId: selectedCollection,
      text: match.query_text,
      evalId: match.id,
      k: kCutoff,
      pool: candidatePool,
      kRrf: rrfK,
      wv: wVec,
      wl: wLex,
      mode: rerankerMode,
    });
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const matched = queries.find(
      (q) => q.id === selectedQueryId && q.query_text.trim() === queryText.trim(),
    );
    void executeCompareQuery({
      collectionId: selectedCollection,
      text: queryText,
      evalId: matched ? matched.id : null,
      k: kCutoff,
      pool: candidatePool,
      kRrf: rrfK,
      wv: wVec,
      wl: wLex,
      mode: rerankerMode,
    });
  };

  const isDirty = Boolean(
    result &&
      (result.collection_id !== selectedCollection ||
        result.query_text !== queryText.trim() ||
        result.k_cutoff !== kCutoff ||
        result.candidate_pool !== Math.max(candidatePool, kCutoff) ||
        result.rrf_k !== rrfK ||
        Math.abs(result.w_vec - wVec) > 0.001 ||
        Math.abs(result.w_lex - wLex) > 0.001 ||
        result.requested_reranker_mode !== rerankerMode),
  );

  const denseRes = result?.strategies.dense;
  const ctxRes = result?.strategies.contextual_rerank;
  const mrrDelta =
    denseRes?.metrics.mrr !== null &&
    denseRes?.metrics.mrr !== undefined &&
    ctxRes?.metrics.mrr !== null &&
    ctxRes?.metrics.mrr !== undefined
      ? ctxRes.metrics.mrr - denseRes.metrics.mrr
      : null;

  const ndcgDelta =
    denseRes?.metrics.ndcg_at_k !== null &&
    denseRes?.metrics.ndcg_at_k !== undefined &&
    ctxRes?.metrics.ndcg_at_k !== null &&
    ctxRes?.metrics.ndcg_at_k !== undefined
      ? ctxRes.metrics.ndcg_at_k - denseRes.metrics.ndcg_at_k
      : null;

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="heading-fluid font-display font-bold text-[#0F172A]">
            Four-Pipeline Retrieval Comparator
          </h1>
          <p className="mt-1 max-w-3xl text-[14px] text-[#475569]">
            Compare Dense Vector, BM25 Lexical, Hybrid RRF, and Contextual Retrieval with pairwise reranking on the same query and corpus.
          </p>
        </div>

        <button
          type="button"
          onClick={() => setShowTuning((prev) => !prev)}
          className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-[13px] font-medium text-[#0F172A] transition-colors hover:bg-[#F1F5F9]"
          aria-expanded={showTuning}
        >
          <SlidersHorizontal size={15} aria-hidden="true" />
          Tuning
          {showTuning ? <CaretUp size={13} aria-hidden="true" /> : <CaretDown size={13} aria-hidden="true" />}
        </button>
      </div>

      {/* Query Control Panel */}
      <form
        onSubmit={handleSubmit}
        className="rounded-lg border border-[#E2E8F0] bg-white p-3.5 shadow-[0_1px_2px_rgba(15,23,42,0.03)] sm:p-4"
      >
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-[276px_1fr_auto]">
          <div>
            <label
              htmlFor="collection-select"
              className="mb-1 block text-[12px] font-medium text-[#334155]"
            >
              Collection
            </label>
            <select
              id="collection-select"
              value={selectedCollection}
              onChange={(e) => setSelectedCollection(e.target.value)}
              className="h-10 w-full truncate rounded-md border border-[#64748B] bg-white px-2.5 text-[13px] text-[#0F172A] focus:border-[#1D4ED8]"
            >
              {collections.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.name}
                </option>
              ))}
            </select>
          </div>

          <div>
            <label
              htmlFor="query-input"
              className="mb-1 block text-[12px] font-medium text-[#334155]"
            >
              Query
            </label>
            <div className="relative">
              <MagnifyingGlass
                size={15}
                className="pointer-events-none absolute top-1/2 left-3 -translate-y-1/2 text-[#64748B]"
                aria-hidden="true"
              />
              <input
                id="query-input"
                type="text"
                value={queryText}
                maxLength={500}
                onChange={(e) => setQueryText(e.target.value)}
                placeholder="Enter a technical query with exact codes or implicit context"
                className="h-10 w-full rounded-md border border-[#64748B] bg-white pr-3 pl-9 text-[13px] text-[#0F172A] placeholder:text-[#64748B] focus:border-[#1D4ED8]"
              />
            </div>
          </div>

          <div className="flex items-end">
            <button
              type="submit"
              disabled={loading || !queryText.trim()}
              className={`nowrap-ctrl inline-flex h-10 w-full cursor-pointer items-center justify-center gap-1.5 rounded-md px-4 text-[13px] font-semibold text-white transition-colors disabled:cursor-not-allowed disabled:opacity-55 lg:w-auto ${
                isDirty
                  ? "bg-[#1E40AF] ring-2 ring-[#1D4ED8]/35 ring-offset-1 hover:bg-[#1E3A8A]"
                  : "bg-[#1D4ED8] hover:bg-[#1E40AF]"
              }`}
            >
              {loading ? "Running..." : isDirty ? "Apply & Compare" : "Compare"}
            </button>
          </div>
        </div>

        {isDirty && (
          <p className="mt-2 text-[12px] font-medium text-[#1D4ED8]">
            Parameters changed. Press Compare to refresh results.
          </p>
        )}

        {/* Seeded Query Selector Pills */}
        {queries.length > 0 && (
          <div className="mt-3 flex flex-wrap items-center gap-1.5 border-t border-[#E2E8F0] pt-3">
            <span className="nowrap-ctrl mr-1 text-[11px] font-medium text-[#475569]">
              Eval queries:
            </span>
            {queries.map((q, idx) => {
              const active = q.id === selectedQueryId && q.query_text === queryText;
              return (
                <button
                  key={q.id}
                  type="button"
                  onClick={() => handleSelectEvalQuery(q.id)}
                  className={`nowrap-ctrl cursor-pointer rounded-md border px-2 py-1 text-[11px] font-medium transition-colors ${
                    active
                      ? "border-[#1D4ED8] bg-[#EFF6FF] text-[#1D4ED8]"
                      : "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155] hover:border-[#CBD5E1] hover:bg-[#F1F5F9]"
                  }`}
                  title={`${formatFailureModeLabel(q.failure_mode)}: ${q.query_text}`}
                >
                  {formatQueryShortLabel(q, idx)}
                </button>
              );
            })}
          </div>
        )}

        {/* Collapsible Hyperparameter Strip */}
        {showTuning && (
          <div className="mt-3 grid grid-cols-1 gap-4 border-t border-[#E2E8F0] pt-3.5 sm:grid-cols-2 lg:grid-cols-6">
            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <label htmlFor="slider-k" className="font-medium text-[#334155]">
                  Top-K
                </label>
                <span className="font-mono-data font-semibold text-[#0F172A]">{kCutoff}</span>
              </div>
              <input
                id="slider-k"
                type="range"
                min={1}
                max={20}
                value={kCutoff}
                onChange={(e) => {
                  const next = Number(e.target.value);
                  setKCutoff(next);
                  if (candidatePool < next) setCandidatePool(next);
                }}
                className="sci-range w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <label htmlFor="slider-pool" className="font-medium text-[#334155]">
                  Pool N
                </label>
                <span className="font-mono-data font-semibold text-[#0F172A]">{candidatePool}</span>
              </div>
              <input
                id="slider-pool"
                type="range"
                min={kCutoff}
                max={40}
                value={candidatePool}
                onChange={(e) => setCandidatePool(Number(e.target.value))}
                className="sci-range w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <label htmlFor="slider-rrf" className="font-medium text-[#334155]">
                  RRF k
                </label>
                <span className="font-mono-data font-semibold text-[#0F172A]">{rrfK}</span>
              </div>
              <input
                id="slider-rrf"
                type="range"
                min={10}
                max={120}
                step={5}
                value={rrfK}
                onChange={(e) => setRrfK(Number(e.target.value))}
                className="sci-range w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <label htmlFor="slider-wvec" className="font-medium text-[#334155]">
                  Vector weight
                </label>
                <span className="font-mono-data font-semibold text-[#0F172A]">
                  {wVec.toFixed(1)}
                </span>
              </div>
              <input
                id="slider-wvec"
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={wVec}
                onChange={(e) => setWVec(Number(e.target.value))}
                className="sci-range w-full"
              />
            </div>

            <div>
              <div className="mb-1 flex items-center justify-between text-[12px]">
                <label htmlFor="slider-wlex" className="font-medium text-[#334155]">
                  Lexical weight
                </label>
                <span className="font-mono-data font-semibold text-[#0F172A]">
                  {wLex.toFixed(1)}
                </span>
              </div>
              <input
                id="slider-wlex"
                type="range"
                min={0}
                max={2}
                step={0.1}
                value={wLex}
                onChange={(e) => setWLex(Number(e.target.value))}
                className="sci-range w-full"
              />
            </div>

            <div>
              <label
                htmlFor="reranker-select"
                className="mb-1 block text-[12px] font-medium text-[#334155]"
              >
                Reranker
              </label>
              <select
                id="reranker-select"
                value={rerankerMode}
                onChange={(e) => setRerankerMode(e.target.value as RerankerMode)}
                className="h-8 w-full rounded-md border border-[#64748B] bg-white px-2 text-[12px] text-[#0F172A]"
              >
                <option value="deterministic">Deterministic</option>
                <option value="cohere" disabled={!availableRerankers.includes("cohere")}>
                  Cohere{availableRerankers.includes("cohere") ? "" : " (no key)"}
                </option>
                <option value="gemini" disabled={!availableRerankers.includes("gemini")}>
                  Gemini{availableRerankers.includes("gemini") ? "" : " (no key)"}
                </option>
              </select>
            </div>
          </div>
        )}
      </form>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-[13px] text-[#991B1B]"
        >
          <WarningCircle size={17} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {/* Ground-Truth & Token Savings Summary Strip */}
      {result && (
        <div className="rounded-lg border border-[#E2E8F0] bg-white px-4 py-3">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-2 text-[12px]">
            <div>
              <span className="text-[#475569]">Formula: </span>
              <span className="font-mono-data font-medium text-[#0F172A]">
                {result.w_vec.toFixed(1)}/({result.rrf_k}+r_vec) + {result.w_lex.toFixed(1)}/({result.rrf_k}+r_lex)
              </span>
            </div>

            <div>
              <span className="text-[#475569]">Prompt tokens: </span>
              <span className="font-mono-data font-semibold text-[#0F172A]">
                {result.token_efficiency.raw_pool_tokens} &rarr; {result.token_efficiency.reranked_topk_tokens}
              </span>
              <span
                className="nowrap-ctrl font-mono-data ml-1.5 rounded bg-[#ECFDF5] px-1.5 py-0.5 text-[11px] font-semibold text-[#047857]"
                title={`Raw top-${result.token_efficiency.top_k} tokens vs pool of ${result.token_efficiency.pool_size}. Including context prefixes: ${result.token_efficiency.contextual_topk_tokens} tok (net -${result.token_efficiency.contextual_savings_pct.toFixed(1)}%).`}
              >
                -{result.token_efficiency.savings_pct.toFixed(1)}% raw
              </span>
              {result.token_efficiency.context_prefix_topk_tokens > 0 && (
                <span className="font-mono-data ml-1.5 text-[11px] text-[#475569]">
                  (+{result.token_efficiency.context_prefix_topk_tokens} ctx, net -{result.token_efficiency.contextual_savings_pct.toFixed(1)}%)
                </span>
              )}
            </div>

            {result.has_ground_truth && (
              <>
                <div>
                  <span className="text-[#475569]">MRR lift: </span>
                  <span className="font-mono-data font-semibold text-[#0F172A]">
                    {formatMetric(denseRes?.metrics.mrr)} &rarr; {formatMetric(ctxRes?.metrics.mrr)}
                  </span>
                  {mrrDelta !== null && (
                    <span
                      className={`font-mono-data ml-1.5 text-[11px] font-semibold ${
                        mrrDelta > 0 ? "text-[#047857]" : mrrDelta < 0 ? "text-[#B91C1C]" : "text-[#475569]"
                      }`}
                    >
                      ({mrrDelta >= 0 ? "+" : ""}{mrrDelta.toFixed(3)})
                    </span>
                  )}
                </div>

                <div>
                  <span className="text-[#475569]">NDCG@{result.k_cutoff} lift: </span>
                  <span className="font-mono-data font-semibold text-[#0F172A]">
                    {formatMetric(denseRes?.metrics.ndcg_at_k)} &rarr; {formatMetric(ctxRes?.metrics.ndcg_at_k)}
                  </span>
                  {ndcgDelta !== null && (
                    <span
                      className={`font-mono-data ml-1.5 text-[11px] font-semibold ${
                        ndcgDelta > 0 ? "text-[#047857]" : ndcgDelta < 0 ? "text-[#B91C1C]" : "text-[#475569]"
                      }`}
                    >
                      ({ndcgDelta >= 0 ? "+" : ""}{ndcgDelta.toFixed(3)})
                    </span>
                  )}
                </div>
              </>
            )}

            <div className="ml-auto flex flex-wrap items-center gap-2">
              {result.db_latency_ms >= 0.5 && (
                <span className="nowrap-ctrl font-mono-data rounded bg-[#F1F5F9] px-2 py-0.5 text-[11px] font-medium text-[#334155]">
                  DB: {result.db_latency_ms.toFixed(1)} ms
                </span>
              )}
              <span className="nowrap-ctrl font-mono-data rounded bg-[#F1F5F9] px-2 py-0.5 text-[11px] font-medium text-[#334155]">
                Reranker: {result.active_reranker_mode}
              </span>
              {result.zero_lexical_match && (
                <span className="nowrap-ctrl rounded bg-[#FFFBEB] px-2 py-0.5 text-[11px] font-medium text-[#92400E]">
                  Zero lexical hits
                </span>
              )}
            </div>
          </div>

          {result.eval_query_notes && (
            <p className="mt-2 border-t border-[#E2E8F0] pt-2 text-[12px] text-[#334155]">
              <span className="font-semibold text-[#0F172A]">
                {formatFailureModeLabel(result.failure_mode)}:
              </span>{" "}
              {result.eval_query_notes}
            </p>
          )}

          {result.reranker_fallback_reason && (
            <p className="mt-2 border-t border-[#E2E8F0] pt-2 text-[12px] text-[#475569]">
              {result.reranker_fallback_reason}
            </p>
          )}
        </div>
      )}

      {/* Loading skeleton */}
      {bootLoading && !result && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          {STRATEGY_ORDER.map((sid) => (
            <div
              key={sid}
              className="h-96 animate-pulse rounded-lg border border-[#E2E8F0] bg-white p-4"
            />
          ))}
        </div>
      )}

      {/* Signature 4-Column Pipeline Comparison Grid */}
      {result && (
        <div className="grid grid-cols-1 gap-4 md:grid-cols-2 xl:grid-cols-4">
          {STRATEGY_ORDER.map((sid) => {
            const strat = result.strategies[sid];
            return (
              <StrategyColumn
                key={sid}
                strategy={strat}
                kCutoff={result.k_cutoff}
                candidatePool={result.candidate_pool}
                hasGroundTruth={result.has_ground_truth}
                stage1Diagnostic={
                  sid === "contextual_rerank" ? result.stage1_diagnostic : undefined
                }
                expandedHit={expandedHit}
                onToggleExpand={(key) =>
                  setExpandedHit((prev) => (prev === key ? null : key))
                }
              />
            );
          })}
        </div>
      )}
    </div>
  );
}

interface StrategyColumnProps {
  strategy: StrategyResult;
  kCutoff: number;
  candidatePool: number;
  hasGroundTruth: boolean;
  stage1Diagnostic?: CompareResponse["stage1_diagnostic"];
  expandedHit: string | null;
  onToggleExpand: (key: string) => void;
}

function StrategyColumn({
  strategy,
  kCutoff,
  candidatePool,
  hasGroundTruth,
  stage1Diagnostic,
  expandedHit,
  onToggleExpand,
}: StrategyColumnProps) {
  const isContextual = strategy.strategy === "contextual_rerank";
  const hasStage1Misses =
    isContextual &&
    hasGroundTruth &&
    stage1Diagnostic &&
    (stage1Diagnostic.missed_in_pool.length > 0 || stage1Diagnostic.in_pool_below_k.length > 0);

  return (
    <section
      aria-label={`${strategy.label} results`}
      className="flex min-w-0 flex-col overflow-hidden rounded-lg border border-[#E2E8F0] bg-white shadow-[0_1px_2px_rgba(15,23,42,0.03)]"
    >
      <div
        className={`border-b border-[#E2E8F0] px-3.5 py-3 ${
          isContextual ? "bg-[#F5F3FF]/50" : "bg-[#F8FAFC]"
        }`}
      >
        <div className="flex items-center justify-between gap-2">
          <h2 className="font-display truncate text-[14px] font-semibold text-[#0F172A]">
            {strategy.label}
          </h2>
          <span className="nowrap-ctrl font-mono-data text-[11px] font-medium text-[#475569]">
            {strategy.latency_ms.toFixed(1)} ms
          </span>
        </div>
        <p className="mt-0.5 text-[11.5px] text-[#475569]">
          {STRATEGY_DESCRIPTIONS[strategy.strategy]}
        </p>

        {hasGroundTruth && (
          <div className="mt-2.5 grid grid-cols-3 gap-1.5 border-t border-[#E2E8F0] pt-2 text-center">
            <div>
              <div className="text-[10px] font-medium uppercase tracking-wide text-[#475569]">
                Recall@{kCutoff}
              </div>
              <div className="font-mono-data text-[12px] font-semibold text-[#0F172A]">
                {formatMetric(strategy.metrics.recall_at_k, 2)}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-medium uppercase tracking-wide text-[#475569]">
                MRR
              </div>
              <div className="font-mono-data text-[12px] font-semibold text-[#0F172A]">
                {formatMetric(strategy.metrics.mrr, 3)}
              </div>
            </div>
            <div>
              <div className="text-[10px] font-medium uppercase tracking-wide text-[#475569]">
                NDCG@{kCutoff}
              </div>
              <div className="font-mono-data text-[12px] font-semibold text-[#0F172A]">
                {formatMetric(strategy.metrics.ndcg_at_k, 3)}
              </div>
            </div>
          </div>
        )}
      </div>

      {hasStage1Misses && stage1Diagnostic && (
        <div className="space-y-1 border-b border-[#FDE68A] bg-[#FFFBEB] px-3.5 py-2 text-[11.5px] text-[#92400E]">
          {stage1Diagnostic.missed_in_pool.map((cid) => {
            const pRank = stage1Diagnostic.pool_ranks[cid];
            return (
              <p key={`miss-${cid}`}>
                <span className="font-mono-data font-semibold">{cid}</span> missed Stage-1 pool (N={candidatePool}
                {pRank ? `, pool #${pRank}` : ""}). Raise Pool N.
              </p>
            );
          })}
          {stage1Diagnostic.in_pool_below_k.map((cid) => {
            const pRank = stage1Diagnostic.pool_ranks[cid];
            const rRank = stage1Diagnostic.reranked_ranks[cid];
            return (
              <p key={`below-${cid}`}>
                <span className="font-mono-data font-semibold">{cid}</span> in Stage-1 pool
                {pRank ? ` (#${pRank})` : ""}, reranked below Top-{kCutoff}
                {rRank ? ` (#${rRank})` : ""}.
              </p>
            );
          })}
        </div>
      )}

      <div className="divide-y divide-[#E2E8F0]">
        {strategy.hits.length === 0 ? (
          <div className="px-4 py-8 text-center text-[13px] text-[#475569]">
            No matching chunks found for this query.
          </div>
        ) : (
          strategy.hits.map((hit) => (
            <HitRow
              key={`${strategy.strategy}-${hit.chunk_id}`}
              strategyId={strategy.strategy}
              hit={hit}
              hasGroundTruth={hasGroundTruth}
              isExpanded={expandedHit === `${strategy.strategy}-${hit.chunk_id}`}
              onToggle={() => onToggleExpand(`${strategy.strategy}-${hit.chunk_id}`)}
            />
          ))
        )}
      </div>
    </section>
  );
}

interface HitRowProps {
  strategyId: StrategyId;
  hit: RankedChunkHit;
  hasGroundTruth: boolean;
  isExpanded: boolean;
  onToggle: () => void;
}

function HitRow({ strategyId, hit, hasGroundTruth, isExpanded, onToggle }: HitRowProps) {
  const isExact = hit.relevance_grade === 2;
  const isPartial = hit.relevance_grade === 1;
  const showContextual = strategyId === "contextual_rerank";

  const rowBg = isExact
    ? "bg-[#ECFDF5]/45"
    : isPartial
      ? "bg-[#FFFBEB]/45"
      : "bg-white";

  return (
    <article className={`px-3.5 py-3 transition-colors ${rowBg}`}>
      <div className="flex items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-1.5">
          <span
            className={`nowrap-ctrl font-mono-data inline-flex h-5 min-w-7 items-center justify-center rounded px-1.5 text-[11px] font-bold ${
              hit.rank === 1 && isExact
                ? "bg-[#047857] text-white"
                : "bg-[#F1F5F9] text-[#0F172A]"
            }`}
          >
            #{hit.rank}
          </span>
          {strategyId !== "dense" && <RankLiftBadge delta={hit.delta_vs_dense} />}
          {hasGroundTruth && isExact && (
            <span className="nowrap-ctrl rounded bg-[#ECFDF5] px-1.5 py-0.5 text-[10px] font-semibold text-[#047857]">
              Exact
            </span>
          )}
          {hasGroundTruth && isPartial && (
            <span className="nowrap-ctrl rounded bg-[#FFFBEB] px-1.5 py-0.5 text-[10px] font-semibold text-[#92400E]">
              Partial
            </span>
          )}
        </div>

        <span className="nowrap-ctrl font-mono-data text-[11px] font-semibold text-[#334155]">
          {hit.score.toFixed(4)}
        </span>
      </div>

      <div className="mt-2 min-w-0">
        <div className="truncate text-[12px] font-semibold text-[#0F172A]">
          {hit.doc_title}
        </div>
        <div className="truncate text-[11px] text-[#475569]">{hit.section_path}</div>
      </div>

      {showContextual && (
        <div className="mt-1.5 rounded border border-[#DDD6FE] bg-[#F5F3FF] px-2 py-1 font-mono-data text-[10.5px] leading-snug text-[#5B21B6]">
          {hit.context_prefix}
        </div>
      )}

      <p className="mt-1.5 line-clamp-3 text-[12px] leading-relaxed text-[#334155]">
        {hit.raw_text}
      </p>

      <div className="mt-2 flex items-center justify-between gap-2 text-[11px] text-[#475569]">
        <span className="font-mono-data">
          {hit.chunk_id} &middot; {hit.token_count} tok
        </span>
        {hit.rerank_breakdown && (
          <button
            type="button"
            onClick={onToggle}
            className="nowrap-ctrl inline-flex cursor-pointer items-center gap-0.5 font-medium text-[#1D4ED8] hover:underline"
            aria-expanded={isExpanded}
          >
            {isExpanded ? "Hide scores" : "Score breakdown"}
            <span className="sr-only"> for {hit.chunk_id}</span>
            {isExpanded ? <CaretUp size={11} aria-hidden="true" /> : <CaretDown size={11} aria-hidden="true" />}
          </button>
        )}
      </div>

      {isExpanded && hit.rerank_breakdown && (
        <div className="mt-2 space-y-1.5 rounded border border-[#E2E8F0] bg-[#F8FAFC] p-2.5">
          {FEATURE_LABELS.map((f) => {
            const val = hit.rerank_breakdown?.[f.key] ?? 0;
            const contrib = val * f.weightValue;
            const displayLabel =
              f.key === "exact_id_match" && !hit.rerank_breakdown?.has_query_identifiers
                ? "Term recall"
                : f.label;
            return (
              <div
                key={f.key}
                className="grid grid-cols-[100px_1fr_68px] items-center gap-2 text-[10.5px]"
              >
                <span className="whitespace-nowrap text-[#334155]">
                  {displayLabel} <span className="text-[#64748B]">{f.weight}</span>
                </span>
                <div className="h-1.5 overflow-hidden rounded-full bg-[#E2E8F0]">
                  <div
                    className="h-full rounded-full bg-[#6D28D9]"
                    style={{ width: `${Math.max(0, Math.min(100, val * 100))}%` }}
                  />
                </div>
                <span className="font-mono-data whitespace-nowrap text-right font-medium text-[#0F172A]">
                  {val.toFixed(2)}{" "}
                  <span className="text-[#475569]">+{contrib.toFixed(2)}</span>
                </span>
              </div>
            );
          })}
          {hit.rerank_breakdown.external_omitted && (
            <div className="border-t border-[#E2E8F0] pt-1.5 text-[10.5px] text-[#92400E]">
              Omitted by external reranker (assigned 0.0000).
            </div>
          )}
          {hit.rerank_breakdown.matched_terms.length > 0 && (
            <div className="border-t border-[#E2E8F0] pt-1.5 text-[10.5px] text-[#475569]">
              Matched:{" "}
              <span className="font-mono-data text-[#0F172A]">
                {hit.rerank_breakdown.matched_terms.join(", ")}
              </span>
            </div>
          )}
        </div>
      )}
    </article>
  );
}
