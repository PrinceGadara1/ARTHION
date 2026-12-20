"use client";

import dynamic from "next/dynamic";

import { PriceChartSkeleton } from "@/components/stock/PriceChartSkeleton";
import { StockLiveFeed } from "@/components/stock/StockLiveFeed";
import type { components } from "@/types/api";

type OHLCVBar = components["schemas"]["OHLCVBar"];

const DynamicPriceChart = dynamic(
  () => import("@/components/stock/PriceChart").then((mod) => mod.PriceChart),
  {
    ssr: false,
    loading: () => <PriceChartSkeleton />,
  }
);

export function PriceChartClient({
  bars,
  symbol,
  loggedIn,
}: {
  bars: OHLCVBar[];
  symbol: string;
  loggedIn: boolean;
}) {
  return (
    <StockLiveFeed symbol={symbol} loggedIn={loggedIn}>
      <DynamicPriceChart bars={bars} symbol={symbol} loggedIn={loggedIn} />
    </StockLiveFeed>
  );
}
