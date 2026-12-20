"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { useEffect, useState } from "react";
import { ChartBar, Columns, Database, Stack } from "@phosphor-icons/react";
import { fetchHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

const NAV_ITEMS = [
  { href: "/", label: "Comparator", icon: Columns },
  { href: "/benchmarks", label: "Benchmarks", icon: ChartBar },
  { href: "/corpus", label: "Corpus", icon: Database },
] as const;

export function NavBar() {
  const pathname = usePathname();
  const [health, setHealth] = useState<HealthResponse | null>(null);

  useEffect(() => {
    let active = true;
    fetchHealth()
      .then((res) => {
        if (active) setHealth(res);
      })
      .catch(() => {
        if (active) setHealth(null);
      });
    return () => {
      active = false;
    };
  }, []);

  const backendLabel = health
    ? health.storage_backend === "supabase_pgvector"
      ? "pgvector + FTS"
      : "SQLite + BM25"
    : "Connecting";

  return (
    <header className="no-print sticky top-0 z-30 border-b border-[#E2E8F0] bg-white/95 backdrop-blur-sm">
      <div className="mx-auto flex h-14 max-w-[1600px] items-center justify-between gap-2 px-3 sm:gap-4 sm:px-6 lg:px-8">
        <div className="flex min-w-0 items-center gap-3 sm:gap-6">
          <Link
            href="/"
            className="nowrap-ctrl flex items-center gap-2 rounded-md py-1 text-[#0F172A] transition-colors hover:text-[#1D4ED8]"
          >
            <span className="flex h-7 w-7 items-center justify-center rounded-md bg-[#0F172A] text-white">
              <Stack size={16} weight="bold" aria-hidden="true" />
            </span>
            <span className="font-display text-[15px] font-bold tracking-tight">
              reranklab
            </span>
          </Link>

          <nav aria-label="Primary navigation" className="flex items-center gap-1">
            {NAV_ITEMS.map((item) => {
              const Icon = item.icon;
              const isActive =
                item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
              return (
                <Link
                  key={item.href}
                  href={item.href}
                  className={`nowrap-ctrl flex items-center gap-1.5 rounded-md px-2.5 py-1.5 text-[13px] font-medium transition-colors sm:px-3 ${
                    isActive
                      ? "bg-[#EFF6FF] text-[#1D4ED8]"
                      : "text-[#475569] hover:bg-[#F1F5F9] hover:text-[#0F172A]"
                  }`}
                  aria-current={isActive ? "page" : undefined}
                >
                  <Icon size={15} weight={isActive ? "bold" : "regular"} aria-hidden="true" />
                  <span className="hidden sm:inline">{item.label}</span>
                  <span className="sr-only sm:hidden">{item.label}</span>
                </Link>
              );
            })}
          </nav>
        </div>

        <div className="hidden items-center gap-2 min-[430px]:flex">
          <span
            className={`nowrap-ctrl font-mono-data inline-flex items-center rounded-md border px-2 py-1 text-[11px] font-medium ${
              health
                ? "border-[#E2E8F0] bg-[#F8FAFC] text-[#334155]"
                : "border-[#FDE68A] bg-[#FFFBEB] text-[#92400E]"
            }`}
            title={
              health
                ? `Storage engine: ${backendLabel}`
                : "Checking backend availability"
            }
          >
            {backendLabel}
          </span>
        </div>
      </div>
    </header>
  );
}
