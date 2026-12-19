"use client";

import { useQuery } from "@tanstack/react-query";
import { AlertTriangle, RefreshCw } from "lucide-react";

import { BreadthBar } from "@/components/markets/BreadthBar";
import { IndexCards } from "@/components/markets/IndexCards";
import { LivePriceProvider } from "@/components/markets/LivePriceProvider";
import { MoversTable } from "@/components/markets/MoversTable";
import { SectorHeatmap } from "@/components/markets/SectorHeatmap";
import type { components } from "@/types/api";

type MarketOverviewResponse = components["schemas"]["MarketOverviewResponse"];

async function fetchOverview(): Promise<MarketOverviewResponse> {
  const response = await fetch("/api/market/overview", {
    headers: { Accept: "application/json" },
  });
  if (!response.ok) {
    throw new Error(`Market overview refresh failed (${response.status})`);
  }
  return (await response.json()) as MarketOverviewResponse;
}

interface MarketsViewProps {
  initialData: MarketOverviewResponse;
  loggedIn?: boolean;
}

export function MarketsView({ initialData, loggedIn = false }: MarketsViewProps) {
  const { data, isFetching, isError } = useQuery<MarketOverviewResponse>({
    queryKey: ["overview"],
    queryFn: fetchOverview,
    initialData,
    refetchInterval: 60_000,
    refetchIntervalInBackground: false,
  });

  return (
    <div className="mx-auto max-w-6xl space-y-6">
      <header className="flex flex-wrap items-end justify-between gap-3">
        <div className="space-y-1">
          <h1 className="text-2xl font-semibold tracking-tight text-foreground">
            Markets
          </h1>
          <p className="text-sm text-muted">
            NIFTY 50 breadth, benchmark indices, sector performance, and daily movers.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-muted tabular-nums">
          {isFetching && (
            <span className="inline-flex items-center gap-1" aria-live="polite">
              <RefreshCw className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              Refreshing
            </span>
          )}
          {data.as_of && <span>Data as of {data.as_of}</span>}
        </div>
      </header>

      {data.is_stale && (
        <div
          role="status"
          className="flex items-start gap-2.5 rounded-xl border border-amber-500/40 bg-amber-500/10 px-4 py-3 text-sm text-foreground"
        >
          <AlertTriangle
            className="mt-0.5 h-4 w-4 shrink-0 text-amber-600 dark:text-amber-400"
            aria-hidden="true"
          />
          <p>
            Market snapshot may be stale{data.as_of ? ` (last trade date ${data.as_of})` : ""}.
            Values reflect the latest available close in storage.
          </p>
        </div>
      )}

      {isError && (
        <div
          role="status"
          className="rounded-xl border border-border bg-card px-4 py-2.5 text-xs text-muted"
        >
          Could not refresh market data just now — showing the last loaded snapshot.
        </div>
      )}

      <LivePriceProvider loggedIn={loggedIn}>
        <IndexCards indices={data.indices} asOf={data.as_of} loggedIn={loggedIn} />
      </LivePriceProvider>
      <BreadthBar breadth={data.breadth} />
      <SectorHeatmap sectors={data.sectors} />
      <MoversTable gainers={data.gainers} losers={data.losers} />

      <footer className="border-t border-border pt-4 text-xs text-muted">
        {data.disclaimer}
      </footer>
    </div>
  );
}
