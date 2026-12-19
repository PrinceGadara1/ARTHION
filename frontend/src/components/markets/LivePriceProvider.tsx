"use client";

import { useCallback, useEffect, type ReactNode } from "react";

import { useWebSocket, type WsFrame } from "@/lib/ws/useWebSocket";
import { usePriceStore } from "@/stores/price-store";

const DEFAULT_INDEX_SYMBOLS = ["NIFTY50", "SENSEX"];

interface LivePriceProviderProps {
  loggedIn: boolean;
  symbols?: string[];
  children?: ReactNode;
}

export function LivePriceProvider({
  loggedIn,
  symbols = DEFAULT_INDEX_SYMBOLS,
  children,
}: LivePriceProviderProps) {
  const setTick = usePriceStore((state) => state.setTick);
  const setStatus = usePriceStore((state) => state.setStatus);

  const handleMessage = useCallback(
    (frame: WsFrame) => {
      if ("error" in frame || "type" in frame) {
        return;
      }
      const { symbol, price, ts } = frame;
      if (
        typeof symbol !== "string" ||
        typeof price !== "number" ||
        !Number.isFinite(price)
      ) {
        return;
      }
      setTick(symbol, price, typeof ts === "string" ? ts : null);
    },
    [setTick]
  );

  const { status } = useWebSocket({
    symbols,
    enabled: loggedIn,
    onMessage: handleMessage,
  });

  useEffect(() => {
    setStatus(loggedIn ? status : "idle");
  }, [loggedIn, status, setStatus]);

  useEffect(() => {
    return () => {
      setStatus("idle");
    };
  }, [setStatus]);

  return <>{children ?? null}</>;
}
