"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { ArrowCounterClockwise, DownloadSimple, Play, Printer, WarningCircle } from "@phosphor-icons/react";
import { MetricBarChart } from "@/components/MetricBarChart";
import { RankLiftBadge } from "@/components/RankLiftBadge";
import {
  escapeCsvCell,
  fetchBenchmarkRuns,
  fetchCollections,
  fetchHealth,
  formatFailureModeLabel,
  isAbortError,
  runBenchmarkSuite,
} from "@/lib/api";
import type {
  BenchmarkSuiteResponse,
  CollectionSummary,
  RerankerMode,
  SavedRunItem,
} from "@/lib/types";
import { STRATEGY_ORDER } from "@/lib/types";

export default function BenchmarksPage() {
  const [collections, setCollections] = useState<CollectionSummary[]>([]);
  const [selectedCollection, setSelectedCollection] = useState<string>("");
  const [kCutoff, setKCutoff] = useState<string>("5");
  const [candidatePool, setCandidatePool] = useState<string>("15");
  const [rrfK, setRrfK] = useState<string>("60");
  const [wVec, setWVec] = useState<string>("1.0");
  const [wLex, setWLex] = useState<string>("1.0");
  const [rerankerMode, setRerankerMode] = useState<RerankerMode>("deterministic");
  const [availableRerankers, setAvailableRerankers] = useState<RerankerMode[]>(["deterministic"]);

  const [suite, setSuite] = useState<BenchmarkSuiteResponse | null>(null);
  const [history, setHistory] = useState<SavedRunItem[]>([]);
  const [loading, setLoading] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);
  const suiteAbortRef = useRef<AbortController | null>(null);

  const loadHistory = useCallback(async (colId: string) => {
    try {
      const items = await fetchBenchmarkRuns(colId);
      setHistory(items);
    } catch {
      // Non-blocking history load
    }
  }, []);

  const parseBoundedParams = useCallback(() => {
    const k = Math.max(1, Math.min(20, Math.round(Number(kCutoff) || 5)));
    const pool = Math.max(k, Math.min(40, Math.round(Number(candidatePool) || 15)));
    const kr = Math.max(1, Math.min(200, Math.round(Number(rrfK) || 60)));
    const parsedVec = Number(wVec);
    const parsedLex = Number(wLex);
    const wv = Number.isFinite(parsedVec) ? Math.max(0, Math.min(2, parsedVec)) : 1.0;
    const wl = Number.isFinite(parsedLex) ? Math.max(0, Math.min(2, parsedLex)) : 1.0;
    return { k, pool, kr, wv, wl };
  }, [candidatePool, kCutoff, rrfK, wLex, wVec]);

  const executeSuite = useCallback(
    async (colId: string) => {
      if (!colId) return;
      const { k, pool, kr, wv, wl } = parseBoundedParams();
      if (wv === 0 && wl === 0) {
        setError("Set at least one RRF weight (w_vec or w_lex) above 0.");
        return;
      }
      setKCutoff(String(k));
      setCandidatePool(String(pool));
      setRrfK(String(kr));
      setWVec(wv.toFixed(1));
      setWLex(wl.toFixed(1));

      suiteAbortRef.current?.abort();
      const controller = new AbortController();
      suiteAbortRef.current = controller;

      setLoading(true);
      setError(null);
      try {
        const res = await runBenchmarkSuite(
          {
            collection_id: colId,
            k_cutoff: k,
            candidate_pool: pool,
            rrf_k: kr,
            w_vec: wv,
            w_lex: wl,
            reranker_mode: rerankerMode,
          },
          controller.signal,
        );
        if (!controller.signal.aborted) {
          setSuite(res);
          void loadHistory(colId);
        }
      } catch (err) {
        if (!isAbortError(err)) {
          setError(err instanceof Error ? err.message : "Benchmark run failed.");
        }
      } finally {
        if (suiteAbortRef.current === controller) {
          setLoading(false);
        }
      }
    },
    [loadHistory, parseBoundedParams, rerankerMode],
  );

  useEffect(() => {
    return () => {
      suiteAbortRef.current?.abort();
    };
  }, []);

  const handleLoadRunParams = (item: SavedRunItem) => {
    setKCutoff(String(item.k_cutoff));
    setCandidatePool(String(item.candidate_pool));
    setRrfK(String(item.rrf_k));
    setWVec(item.w_vec.toFixed(1));
    setWLex(item.w_lex.toFixed(1));
    if (
      item.reranker_mode === "deterministic" ||
      item.reranker_mode === "cohere" ||
      item.reranker_mode === "gemini"
    ) {
      setRerankerMode(item.reranker_mode);
    }
    window.scrollTo({ top: 0, behavior: "smooth" });
  };

  useEffect(() => {
    let active = true;
    Promise.all([fetchCollections(), fetchHealth().catch(() => null)])
      .then(([cols, health]) => {
        if (!active) return;
        setCollections(cols);
        if (health) setAvailableRerankers(health.available_rerankers);
        const preferred = cols.find((c) => c.id === "eu-compliance-billing") ?? cols[0];
        if (preferred) {
          setSelectedCollection(preferred.id);
        }
      })
      .catch((err) => {
        if (active) setError(err instanceof Error ? err.message : "Could not load collections.");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    if (!selectedCollection) return;
    void loadHistory(selectedCollection);
    void executeSuite(selectedCollection);
    // Run automatically when switching collection; parameter changes run on button click
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [selectedCollection]);

  const handleExportCsv = () => {
    if (!suite) return;
    const header = [
      "query_id",
      "failure_mode",
      "query_text",
      "k_cutoff",
      "dense_first_rank",
      "bm25_first_rank",
      "rrf_first_rank",
      "ctx_rerank_first_rank",
      "rank_status",
      "rank_lift_vs_dense",
      "dense_ndcg_at_k",
      "ctx_rerank_ndcg_at_k",
      "ctx_rerank_recall_at_k",
      "ctx_rerank_mrr",
      "raw_token_savings_pct",
      "contextual_token_savings_pct",
    ];
    const lines = [header.join(",")];
    for (const row of suite.per_query) {
      lines.push(
        [
          row.query_id,
          row.failure_mode,
          row.query_text,
          suite.k_cutoff,
          row.dense_first_rank,
          row.bm25_first_rank,
          row.rrf_first_rank,
          row.ctx_rerank_first_rank,
          row.rank_status,
          row.rank_lift_vs_dense,
          row.dense_ndcg_at_k,
          row.ctx_rerank_ndcg_at_k,
          row.ctx_rerank_recall_at_k,
          row.ctx_rerank_mrr,
          row.token_savings_pct,
          row.contextual_savings_pct,
        ]
          .map(escapeCsvCell)
          .join(","),
      );
    }
    const blob = new Blob([lines.join("\n")], { type: "text/csv;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `reranklab-${suite.collection_id}-${suite.run_id}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  };

  const handleExportJson = () => {
    if (!suite) return;
    const blob = new Blob([JSON.stringify(suite, null, 2)], { type: "application/json" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `reranklab-${suite.collection_id}-${suite.run_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-end justify-between gap-3">
        <div>
          <h1 className="heading-fluid font-display font-bold text-[#0F172A]">
            Suite Ablation Benchmarks
          </h1>
          <p className="mt-1 max-w-3xl text-[14px] text-[#475569]">
            Evaluate every ground-truth query in a collection across all four retrieval strategies and export reproducible IR reports.
          </p>
        </div>

        <div className="no-print flex flex-wrap items-center gap-2">
          <button
            type="button"
            disabled={!suite}
            onClick={handleExportCsv}
            className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#0F172A] transition-colors hover:bg-[#F1F5F9] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <DownloadSimple size={14} aria-hidden="true" />
            CSV
          </button>
          <button
            type="button"
            disabled={!suite}
            onClick={handleExportJson}
            className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#0F172A] transition-colors hover:bg-[#F1F5F9] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <DownloadSimple size={14} aria-hidden="true" />
            JSON
          </button>
          <button
            type="button"
            disabled={!suite}
            onClick={() => window.print()}
            className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1.5 rounded-md border border-[#CBD5E1] bg-white px-3 py-1.5 text-[12.5px] font-medium text-[#0F172A] transition-colors hover:bg-[#F1F5F9] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Printer size={14} aria-hidden="true" />
            Print A4
          </button>
        </div>
      </div>

      {/* Run Controls */}
      <div className="no-print rounded-lg border border-[#E2E8F0] bg-white p-4">
        <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 lg:grid-cols-[240px_90px_95px_90px_90px_90px_130px_auto] lg:items-end">
          <div>
            <label htmlFor="bench-collection" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Collection
            </label>
            <select
              id="bench-collection"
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

          <div>
            <label htmlFor="bench-k" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Top-K
            </label>
            <input
              id="bench-k"
              type="number"
              min={1}
              max={20}
              value={kCutoff}
              onChange={(e) => setKCutoff(e.target.value)}
              className="font-mono-data h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="bench-pool" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Pool N
            </label>
            <input
              id="bench-pool"
              type="number"
              min={1}
              max={40}
              value={candidatePool}
              onChange={(e) => setCandidatePool(e.target.value)}
              className="font-mono-data h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="bench-rrf" className="mb-1 block text-[12px] font-medium text-[#334155]">
              RRF k
            </label>
            <input
              id="bench-rrf"
              type="number"
              min={1}
              max={200}
              value={rrfK}
              onChange={(e) => setRrfK(e.target.value)}
              className="font-mono-data h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="bench-wv" className="mb-1 block text-[12px] font-medium text-[#334155]">
              w_vec
            </label>
            <input
              id="bench-wv"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={wVec}
              onChange={(e) => setWVec(e.target.value)}
              className="font-mono-data h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="bench-wl" className="mb-1 block text-[12px] font-medium text-[#334155]">
              w_lex
            </label>
            <input
              id="bench-wl"
              type="number"
              min={0}
              max={2}
              step={0.1}
              value={wLex}
              onChange={(e) => setWLex(e.target.value)}
              className="font-mono-data h-9 w-full rounded-md border border-[#64748B] px-2.5 text-[13px] text-[#0F172A]"
            />
          </div>

          <div>
            <label htmlFor="bench-mode" className="mb-1 block text-[12px] font-medium text-[#334155]">
              Reranker
            </label>
            <select
              id="bench-mode"
              value={rerankerMode}
              onChange={(e) => setRerankerMode(e.target.value as RerankerMode)}
              className="h-9 w-full rounded-md border border-[#64748B] bg-white px-2 text-[12.5px] text-[#0F172A]"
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

          <button
            type="button"
            disabled={loading || !selectedCollection}
            onClick={() => void executeSuite(selectedCollection)}
            className="nowrap-ctrl inline-flex h-9 cursor-pointer items-center justify-center gap-1.5 rounded-md bg-[#1D4ED8] px-4 text-[13px] font-semibold text-white transition-colors hover:bg-[#1E40AF] disabled:cursor-not-allowed disabled:opacity-55"
          >
            <Play size={14} weight="fill" aria-hidden="true" />
            {loading ? "Running..." : "Run Suite"}
          </button>
        </div>
      </div>

      {error && (
        <div
          role="alert"
          className="flex items-start gap-2 rounded-md border border-[#FECACA] bg-[#FEF2F2] px-3.5 py-2.5 text-[13px] text-[#991B1B]"
        >
          <WarningCircle size={17} className="mt-0.5 shrink-0" aria-hidden="true" />
          <span>{error}</span>
        </div>
      )}

      {suite && (
        <>
          <div className="print-flat flex flex-wrap items-center gap-x-6 gap-y-2 rounded-lg border border-[#E2E8F0] bg-white px-4 py-3 text-[12.5px]">
            <div>
              <span className="text-[#475569]">Run ID: </span>
              <span className="font-mono-data font-medium text-[#0F172A]">{suite.run_id}</span>
            </div>
            <div>
              <span className="text-[#475569]">Queries evaluated: </span>
              <span className="font-mono-data font-semibold text-[#0F172A]">{suite.query_count}</span>
            </div>
            <div>
              <span className="text-[#475569]">Avg token reduction: </span>
              <span className="font-mono-data rounded bg-[#ECFDF5] px-1.5 py-0.5 font-semibold text-[#047857]">
                -{suite.avg_token_savings_pct.toFixed(1)}% raw
              </span>
              <span className="font-mono-data ml-1.5 text-[11.5px] text-[#475569]">
                (net -{suite.avg_contextual_savings_pct.toFixed(1)}% w/ prefix)
              </span>
            </div>
            <div>
              <span className="text-[#475569]">Params: </span>
              <span className="font-mono-data text-[#0F172A]">
                K={suite.k_cutoff}, N={suite.candidate_pool}, k_rrf={suite.rrf_k}, w=({suite.w_vec.toFixed(1)}, {suite.w_lex.toFixed(1)})
              </span>
            </div>
          </div>

          <MetricBarChart aggregates={suite.aggregates} kCutoff={suite.k_cutoff} />

          {/* Strategy Summary Table */}
          <div className="print-flat overflow-hidden rounded-lg border border-[#E2E8F0] bg-white">
            <div className="border-b border-[#E2E8F0] bg-[#F8FAFC] px-4 py-2.5">
              <h2 className="font-display text-[14px] font-semibold text-[#0F172A]">
                Pipeline Metrics Matrix (K={suite.k_cutoff})
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[680px] border-collapse text-left text-[12.5px]">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[11px] font-semibold uppercase tracking-wide text-[#475569]">
                    <th className="px-4 py-2.5">Strategy</th>
                    <th className="px-3 py-2.5 text-right">Recall@1</th>
                    <th className="px-3 py-2.5 text-right">Recall@3</th>
                    <th className="px-3 py-2.5 text-right">Recall@{suite.k_cutoff}</th>
                    <th className="px-3 py-2.5 text-right">MRR</th>
                    <th className="px-3 py-2.5 text-right">NDCG@{suite.k_cutoff}</th>
                    <th className="px-3 py-2.5 text-right">Median ms</th>
                    <th className="px-3 py-2.5 text-right">p95 ms</th>
                    <th className="px-4 py-2.5 text-right">Avg Tokens</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {STRATEGY_ORDER.map((sid) => {
                    const row = suite.aggregates[sid];
                    const isTop = sid === "contextual_rerank";
                    return (
                      <tr key={sid} className={isTop ? "bg-[#ECFDF5]/40 font-medium" : "bg-white"}>
                        <td className="px-4 py-2.5 font-medium text-[#0F172A]">{row.label}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right">{row.recall_at_1.toFixed(3)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right">{row.recall_at_3.toFixed(3)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right">{row.recall_at_k.toFixed(3)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right font-semibold text-[#0F172A]">{row.mrr.toFixed(3)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right font-semibold text-[#0F172A]">{row.ndcg_at_k.toFixed(3)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right text-[#475569]">{row.median_latency_ms.toFixed(2)}</td>
                        <td className="font-mono-data px-3 py-2.5 text-right text-[#475569]">{row.p95_latency_ms.toFixed(2)}</td>
                        <td className="font-mono-data px-4 py-2.5 text-right text-[#334155]">{row.avg_tokens_sent.toFixed(0)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </div>

          {/* Per-Query Failure Drilldown */}
          <div className="print-flat overflow-hidden rounded-lg border border-[#E2E8F0] bg-white">
            <div className="border-b border-[#E2E8F0] bg-[#F8FAFC] px-4 py-2.5">
              <h2 className="font-display text-[14px] font-semibold text-[#0F172A]">
                Per-Query Rank &amp; Failure Drilldown
              </h2>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[820px] border-collapse text-left text-[12.5px]">
                <thead>
                  <tr className="border-b border-[#E2E8F0] text-[11px] font-semibold uppercase tracking-wide text-[#475569]">
                    <th className="px-4 py-2.5">Query</th>
                    <th className="px-3 py-2.5">Failure Mode</th>
                    <th className="px-2.5 py-2.5 text-right">Dense #</th>
                    <th className="px-2.5 py-2.5 text-right">BM25 #</th>
                    <th className="px-2.5 py-2.5 text-right">RRF #</th>
                    <th className="px-2.5 py-2.5 text-right">Ctx+RR #</th>
                    <th className="px-3 py-2.5 text-center">Lift</th>
                    <th className="px-3 py-2.5 text-right">Dense NDCG@{suite.k_cutoff}</th>
                    <th className="px-3 py-2.5 text-right">Ctx+RR NDCG@{suite.k_cutoff}</th>
                    <th className="px-4 py-2.5 text-right">Saved</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#E2E8F0]">
                  {suite.per_query.map((q) => (
                    <tr key={q.query_id} className="hover:bg-[#F8FAFC]">
                      <td className="max-w-[300px] px-4 py-2.5 text-[#0F172A]">{q.query_text}</td>
                      <td className="px-3 py-2.5">
                        <span className="nowrap-ctrl rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[11px] font-medium text-[#334155]">
                          {formatFailureModeLabel(q.failure_mode)}
                        </span>
                      </td>
                      <td className="font-mono-data px-2.5 py-2.5 text-right text-[#475569]">
                        {q.dense_first_rank ? `#${q.dense_first_rank}` : "miss"}
                      </td>
                      <td className="font-mono-data px-2.5 py-2.5 text-right text-[#475569]">
                        {q.bm25_first_rank ? `#${q.bm25_first_rank}` : "miss"}
                      </td>
                      <td className="font-mono-data px-2.5 py-2.5 text-right text-[#475569]">
                        {q.rrf_first_rank ? `#${q.rrf_first_rank}` : "miss"}
                      </td>
                      <td className="font-mono-data px-2.5 py-2.5 text-right font-semibold text-[#0F172A]">
                        {q.ctx_rerank_first_rank ? `#${q.ctx_rerank_first_rank}` : "miss"}
                      </td>
                      <td className="px-3 py-2.5 text-center">
                        <RankLiftBadge delta={q.rank_lift_vs_dense} status={q.rank_status} />
                      </td>
                      <td className="font-mono-data px-3 py-2.5 text-right text-[#475569]">
                        {q.dense_ndcg_at_k.toFixed(3)}
                      </td>
                      <td className="font-mono-data px-3 py-2.5 text-right font-semibold text-[#047857]">
                        {q.ctx_rerank_ndcg_at_k.toFixed(3)}
                      </td>
                      <td className="font-mono-data px-4 py-2.5 text-right text-[#334155]">
                        -{q.token_savings_pct.toFixed(1)}%
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}

      {/* Recent Persisted Runs */}
      {history.length > 0 && (
        <div className="no-print overflow-hidden rounded-lg border border-[#E2E8F0] bg-white">
          <div className="border-b border-[#E2E8F0] bg-[#F8FAFC] px-4 py-2.5">
            <h2 className="font-display text-[14px] font-semibold text-[#0F172A]">
              Saved Benchmark Runs
            </h2>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full min-w-[620px] border-collapse text-left text-[12px]">
              <thead>
                <tr className="border-b border-[#E2E8F0] text-[11px] font-semibold uppercase tracking-wide text-[#475569]">
                  <th className="px-4 py-2">Run ID</th>
                  <th className="px-3 py-2">Params</th>
                  <th className="px-3 py-2 text-right">Queries</th>
                  <th className="px-3 py-2 text-right">Ctx+RR MRR</th>
                  <th className="px-3 py-2 text-right">Ctx+RR NDCG@K</th>
                  <th className="px-3 py-2 text-right">Net Saved</th>
                  <th className="px-3 py-2 text-right">Created</th>
                  <th className="px-4 py-2 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#E2E8F0]">
                {history.slice(0, 8).map((item) => {
                  const ctxMetrics = item.metrics_summary.contextual_rerank as
                    | { mrr?: number; ndcg_at_5?: number; ndcg_at_k?: number }
                    | undefined;
                  const ndcgVal = ctxMetrics?.ndcg_at_k ?? ctxMetrics?.ndcg_at_5;
                  const netSavedVal =
                    typeof item.metrics_summary.avg_contextual_savings_pct === "number"
                      ? item.metrics_summary.avg_contextual_savings_pct
                      : null;
                  const curCtx = suite?.aggregates.contextual_rerank;
                  const isCurrent = suite?.run_id === item.id;
                  const mrrDiff =
                    !isCurrent && curCtx && ctxMetrics?.mrr !== undefined
                      ? curCtx.mrr - ctxMetrics.mrr
                      : null;
                  const ndcgDiff =
                    !isCurrent && curCtx && ndcgVal !== undefined
                      ? curCtx.ndcg_at_k - ndcgVal
                      : null;
                  const savedDiff =
                    !isCurrent && suite && netSavedVal !== null
                      ? suite.avg_contextual_savings_pct - netSavedVal
                      : null;

                  const fmtDiff = (d: number | null, digits: number, suffix = "") => {
                    if (d === null || Math.abs(d) < 0.0005) return null;
                    const cls = d > 0 ? "text-[#047857]" : "text-[#B91C1C]";
                    return (
                      <span className={`ml-1 text-[10.5px] font-semibold ${cls}`}>
                        ({d > 0 ? "+" : ""}
                        {d.toFixed(digits)}
                        {suffix})
                      </span>
                    );
                  };

                  return (
                    <tr key={item.id} className={isCurrent ? "bg-[#EFF6FF]/50" : undefined}>
                      <td className="font-mono-data px-4 py-2 text-[#0F172A]">
                        {item.id}
                        {isCurrent && (
                          <span className="nowrap-ctrl ml-1.5 rounded bg-[#EFF6FF] px-1.5 py-0.5 text-[10px] font-semibold text-[#1D4ED8]">
                            Current
                          </span>
                        )}
                      </td>
                      <td className="font-mono-data px-3 py-2 text-[#475569]">
                        K={item.k_cutoff} N={item.candidate_pool} k={item.rrf_k} ({item.w_vec}/{item.w_lex})
                      </td>
                      <td className="font-mono-data px-3 py-2 text-right">{item.query_count}</td>
                      <td className="font-mono-data px-3 py-2 text-right font-medium text-[#0F172A]">
                        {ctxMetrics?.mrr !== undefined ? ctxMetrics.mrr.toFixed(3) : "N/A"}
                        {fmtDiff(mrrDiff, 3)}
                      </td>
                      <td className="font-mono-data px-3 py-2 text-right font-medium text-[#0F172A]">
                        {ndcgVal !== undefined ? ndcgVal.toFixed(3) : "N/A"}
                        {fmtDiff(ndcgDiff, 3)}
                      </td>
                      <td className="font-mono-data px-3 py-2 text-right text-[#334155]">
                        {netSavedVal !== null ? `-${netSavedVal.toFixed(1)}%` : "N/A"}
                        {fmtDiff(savedDiff, 1, "%")}
                      </td>
                      <td className="font-mono-data px-3 py-2 text-right text-[#475569]">
                        {new Date(item.created_at).toLocaleString()}
                      </td>
                      <td className="px-4 py-2 text-right">
                        <button
                          type="button"
                          onClick={() => handleLoadRunParams(item)}
                          className="nowrap-ctrl inline-flex cursor-pointer items-center gap-1 rounded border border-[#CBD5E1] bg-white px-2 py-1 text-[11px] font-medium text-[#0F172A] transition-colors hover:bg-[#F1F5F9]"
                        >
                          <ArrowCounterClockwise size={12} aria-hidden="true" />
                          Load params
                          <span className="sr-only"> from {item.id}</span>
                        </button>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
