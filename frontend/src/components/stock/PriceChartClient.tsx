"use client";

import { useQuery } from "@tanstack/react-query";
import dynamic from "next/dynamic";

import { GlassCard } from "@/components/motion/GlassCard";
import { PriceChartSkeleton } from "@/components/stock/PriceChartSkeleton";
import { StockLiveFeed } from "@/components/stock/StockLiveFeed";
import type { components } from "@/types/api";

type StockOHLCVResponse = components["schemas"]["StockOHLCVResponse"];

const OHLCV_DAYS = 750;

const DynamicPriceChart = dynamic(
  () => import("@/components/stock/PriceChart").then((mod) => mod.PriceChart),
  {
    ssr: false,
    loading: () => <PriceChartSkeleton />,
  }
);

async function fetchStockOhlcv(symbol: string): Promise<StockOHLCVResponse> {
  const response = await fetch(
    `/api/stocks/${encodeURIComponent(symbol)}/ohlcv?days=${OHLCV_DAYS}`,
    { headers: { Accept: "application/json" } }
  );
  if (!response.ok) {
    throw new Error(`OHLCV fetch failed (${response.status})`);
  }
  return (await response.json()) as StockOHLCVResponse;
}

export function PriceChartClient({
  symbol,
  loggedIn,
}: {
  symbol: string;
  loggedIn: boolean;
}) {
  const { data, isLoading, isError, refetch } = useQuery<StockOHLCVResponse>({
    queryKey: ["stock-ohlcv", symbol, OHLCV_DAYS],
    queryFn: () => fetchStockOhlcv(symbol),
    staleTime: 60_000,
    refetchOnWindowFocus: false,
  });

  if (isError) {
    return (
      <GlassCard className="flex flex-wrap items-center justify-between gap-3 p-6 text-sm text-muted">
        <span>Unable to load historical price chart for {symbol}.</span>
        <button
          type="button"
          onClick={() => void refetch()}
          className="rounded-full border border-border bg-card px-3.5 py-1.5 text-xs font-medium text-foreground transition-colors hover:border-accent hover:text-accent focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-accent"
        >
          Retry
        </button>
      </GlassCard>
    );
  }

  if (isLoading || !data) {
    return <PriceChartSkeleton />;
  }

  return (
    <StockLiveFeed symbol={symbol} loggedIn={loggedIn}>
      <DynamicPriceChart bars={data.bars} symbol={symbol} loggedIn={loggedIn} />
    </StockLiveFeed>
  );
}
