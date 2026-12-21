import type { Metadata } from "next";

import { GlassCard } from "@/components/motion";
import { ScreenerView } from "@/components/screener/ScreenerView";
import { apiFetch } from "@/lib/api";
import {
  extractSectors,
  parseFilters,
  type ScreenerUniverseItem,
} from "@/lib/screener-filters";
import type { components } from "@/types/api";

type ScreenerUniverseResponse =
  components["schemas"]["ScreenerUniverseResponse"];

export const metadata: Metadata = {
  title: "Screener | StockX",
  description:
    "Filter and sort NIFTY 50 stocks by sector, signal, risk rating, market cap, P/E ratio, and sentiment trend with shareable URLs.",
};

const MAX_DEV_STRESS_ROWS = 2000;

function expandForDevStress(
  baseRows: ScreenerUniverseItem[],
  targetCount: number
): ScreenerUniverseItem[] {
  if (baseRows.length === 0 || targetCount <= baseRows.length) {
    return baseRows;
  }
  const expanded: ScreenerUniverseItem[] = [];
  for (let i = 0; i < targetCount; i += 1) {
    const src = baseRows[i % baseRows.length];
    const cycle = Math.floor(i / baseRows.length);
    expanded.push(
      cycle === 0 ? src : { ...src, symbol: `${src.symbol}#${cycle + 1}` }
    );
  }
  return expanded;
}

interface ScreenerPageProps {
  searchParams: Promise<Record<string, string | string[] | undefined>>;
}

export default async function ScreenerPage({
  searchParams,
}: ScreenerPageProps) {
  const resolvedParams = await searchParams;

  let data: ScreenerUniverseResponse | null = null;
  let errorMessage: string | null = null;

  try {
    data = await apiFetch<ScreenerUniverseResponse>("/screener/universe", {
      revalidate: 60,
    });
  } catch (err) {
    errorMessage =
      err instanceof Error ? err.message : "Failed to load screener universe";
  }

  if (!data) {
    return (
      <div className="mx-auto max-w-5xl space-y-4">
        <h1 className="font-display text-3xl tracking-tight text-foreground sm:text-4xl">
          Screener
        </h1>
        <GlassCard className="p-6 text-sm text-muted">
          Unable to load NIFTY 50 screener data right now
          {errorMessage ? ` (${errorMessage})` : ""}. Please retry in a moment.
        </GlassCard>
      </div>
    );
  }

  let rows = data.stocks;
  let devStressCount: number | null = null;

  // Dev-only stress mode to prove table virtualisation (ignored in production builds).
  if (process.env.NODE_ENV !== "production") {
    const rawStress = Array.isArray(resolvedParams.stress)
      ? resolvedParams.stress[0]
      : resolvedParams.stress;
    const parsedStress = rawStress ? Number.parseInt(rawStress, 10) : NaN;
    if (Number.isFinite(parsedStress) && parsedStress > rows.length) {
      const clamped = Math.min(parsedStress, MAX_DEV_STRESS_ROWS);
      rows = expandForDevStress(rows, clamped);
      devStressCount = rows.length;
    }
  }

  const availableSectors = extractSectors(rows);
  const initialFilters = parseFilters(resolvedParams, availableSectors);

  return (
    <ScreenerView
      rows={rows}
      initialFilters={initialFilters}
      asOf={data.as_of}
      disclaimer={data.disclaimer}
      devStressCount={devStressCount}
    />
  );
}
