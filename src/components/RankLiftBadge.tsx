"use client";

import { ArrowDown, ArrowUp, Minus } from "@phosphor-icons/react";
import type { RankStatus } from "@/lib/types";

interface RankLiftBadgeProps {
  delta: number | null | undefined;
  status?: RankStatus;
  prefix?: string;
}

export function RankLiftBadge({ delta, status, prefix = "" }: RankLiftBadgeProps) {
  if (status === "recovered") {
    return (
      <span
        className="nowrap-ctrl font-mono-data inline-flex items-center gap-0.5 rounded bg-[#ECFDF5] px-1.5 py-0.5 text-[11px] font-semibold text-[#047857]"
        title="Recovered a chunk missed completely by Dense Vector baseline"
      >
        <ArrowUp size={11} weight="bold" aria-hidden="true" />
        Recovered
      </span>
    );
  }

  if (status === "missed") {
    return (
      <span
        className="nowrap-ctrl font-mono-data inline-flex items-center rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[11px] font-medium text-[#475569]"
        title="Missed by both Dense Vector and Contextual + Rerank"
      >
        Missed
      </span>
    );
  }

  if (delta === null || delta === undefined) {
    if (status === "dropped") {
      return (
        <span
          className="nowrap-ctrl font-mono-data inline-flex items-center gap-0.5 rounded bg-[#FEF2F2] px-1.5 py-0.5 text-[11px] font-semibold text-[#B91C1C]"
          title="Found by Dense Vector but missed by Contextual + Rerank"
        >
          <ArrowDown size={11} weight="bold" aria-hidden="true" />
          Dropped
        </span>
      );
    }
    return null;
  }

  if (delta > 0) {
    return (
      <span
        className="nowrap-ctrl font-mono-data inline-flex items-center gap-0.5 rounded bg-[#ECFDF5] px-1.5 py-0.5 text-[11px] font-semibold text-[#047857]"
        title={`Moved up ${delta} position${delta === 1 ? "" : "s"} vs Dense Vector`}
      >
        <ArrowUp size={11} weight="bold" aria-hidden="true" />
        {prefix}+{delta}
      </span>
    );
  }

  if (delta < 0) {
    return (
      <span
        className="nowrap-ctrl font-mono-data inline-flex items-center gap-0.5 rounded bg-[#FEF2F2] px-1.5 py-0.5 text-[11px] font-semibold text-[#B91C1C]"
        title={`Moved down ${Math.abs(delta)} position${Math.abs(delta) === 1 ? "" : "s"} vs Dense Vector`}
      >
        <ArrowDown size={11} weight="bold" aria-hidden="true" />
        {prefix}{delta}
      </span>
    );
  }

  return (
    <span
      className="nowrap-ctrl font-mono-data inline-flex items-center gap-0.5 rounded bg-[#F1F5F9] px-1.5 py-0.5 text-[11px] font-medium text-[#475569]"
      title="Same rank as Dense Vector baseline"
    >
      <Minus size={10} weight="bold" aria-hidden="true" />
      0
    </span>
  );
}
