"use client";

import type { AggregateStrategyMetrics, StrategyId } from "@/lib/types";
import { STRATEGY_ORDER } from "@/lib/types";

interface MetricBarChartProps {
  aggregates: Record<StrategyId, AggregateStrategyMetrics>;
  kCutoff?: number;
}

const SERIES: { key: StrategyId; label: string; color: string }[] = [
  { key: "dense", label: "Dense Vector", color: "#94A3B8" },
  { key: "bm25", label: "BM25 Lexical", color: "#64748B" },
  { key: "hybrid_rrf", label: "Hybrid RRF", color: "#1D4ED8" },
  { key: "contextual_rerank", label: "Contextual + Rerank", color: "#059669" },
];

export function MetricBarChart({ aggregates, kCutoff = 5 }: MetricBarChartProps) {
  const metrics: {
    key: keyof Pick<
      AggregateStrategyMetrics,
      "recall_at_1" | "recall_at_3" | "recall_at_k" | "mrr" | "ndcg_at_k"
    >;
    label: string;
  }[] = [
    { key: "recall_at_1", label: "Recall@1" },
    { key: "recall_at_3", label: "Recall@3" },
    { key: "recall_at_k", label: `Recall@${kCutoff}` },
    { key: "mrr", label: "MRR" },
    { key: "ndcg_at_k", label: `NDCG@${kCutoff}` },
  ];

  return (
    <div className="print-flat rounded-lg border border-[#E2E8F0] bg-white p-4 sm:p-5">
      <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
        <h2 className="font-display text-[15px] font-semibold text-[#0F172A]">
          Aggregate IR Metric Comparison (K={kCutoff})
        </h2>
        <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5">
          {SERIES.map((s) => (
            <span
              key={s.key}
              className="nowrap-ctrl inline-flex items-center gap-1.5 text-[12px] text-[#334155]"
            >
              <span
                className="inline-block h-2.5 w-2.5 rounded-sm"
                style={{ backgroundColor: s.color }}
                aria-hidden="true"
              />
              {s.label}
            </span>
          ))}
        </div>
      </div>

      <div className="space-y-4">
        {metrics.map((metric) => (
          <div key={metric.key} className="grid grid-cols-1 gap-2 sm:grid-cols-[88px_1fr] sm:items-center">
            <div className="font-mono-data text-[12px] font-semibold text-[#0F172A]">
              {metric.label}
            </div>
            <div className="space-y-1.5">
              {STRATEGY_ORDER.map((sid) => {
                const meta = SERIES.find((x) => x.key === sid)!;
                const val = aggregates[sid]?.[metric.key] ?? 0;
                const pct = Math.max(0, Math.min(100, val * 100));
                return (
                  <div key={sid} className="flex items-center gap-2.5">
                    <div
                      className="h-3.5 flex-1 overflow-hidden rounded-sm bg-[#F1F5F9]"
                      role="img"
                      aria-label={`${meta.label} ${metric.label}: ${val.toFixed(3)}`}
                    >
                      <div
                        className="h-full rounded-sm transition-[width] duration-300"
                        style={{
                          width: `${pct}%`,
                          backgroundColor: meta.color,
                        }}
                      />
                    </div>
                    <span className="font-mono-data w-11 text-right text-[11px] font-medium text-[#334155]">
                      {val.toFixed(3)}
                    </span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
}
