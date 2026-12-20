"use client";

import { useMemo, type ReactNode } from "react";

import { LivePriceProvider } from "@/components/markets/LivePriceProvider";

interface StockLiveFeedProps {
  symbol: string;
  loggedIn: boolean;
  children?: ReactNode;
}

/**
 * Enables `/ws/prices` for a single viewed stock when logged in, reusing
 * `LivePriceProvider` + `useWebSocket` with `symbols=[symbol]`.
 */
export function StockLiveFeed({
  symbol,
  loggedIn,
  children,
}: StockLiveFeedProps) {
  const symbols = useMemo(() => [symbol.trim().toUpperCase()], [symbol]);

  return (
    <LivePriceProvider loggedIn={loggedIn} symbols={symbols}>
      {children}
    </LivePriceProvider>
  );
}
