import { create } from "zustand";

import type { WsStatus } from "@/lib/ws/useWebSocket";

export interface PriceEntry {
  price: number;
  ts: string | null;
  receivedAt: number;
}

interface PriceStoreState {
  prices: Record<string, PriceEntry>;
  status: WsStatus;
  setTick: (symbol: string, price: number, ts: string | null) => void;
  setStatus: (status: WsStatus) => void;
}

export const usePriceStore = create<PriceStoreState>((set) => ({
  prices: {},
  status: "idle",
  setTick: (symbol, price, ts) =>
    set((state) => ({
      prices: {
        ...state.prices,
        [symbol.trim().toUpperCase()]: { price, ts, receivedAt: Date.now() },
      },
    })),
  setStatus: (status) => set({ status }),
}));

/** Subscribe to a single symbol so a tick only re-renders that symbol's card. */
export function usePrice(symbol: string): PriceEntry | undefined {
  const key = symbol.trim().toUpperCase();
  return usePriceStore((state) => state.prices[key]);
}

export function useWsStatus(): WsStatus {
  return usePriceStore((state) => state.status);
}
