import type { components } from "@/types/api";

export type WatchlistQuoteItem = components["schemas"]["WatchlistQuoteItem"];
export type WatchlistQuotesResponse =
  components["schemas"]["WatchlistQuotesResponse"];

export const WATCHLIST_QUERY_KEY = ["watchlist"] as const;

export function normalizeWatchlistSymbol(symbol: string): string {
  return symbol.trim().toUpperCase().replace(/\.NS$/, "");
}

export function isInWatchlist(
  data: WatchlistQuotesResponse | undefined,
  symbol: string
): boolean {
  if (!data) {
    return false;
  }
  const clean = normalizeWatchlistSymbol(symbol);
  return data.items.some(
    (item) => normalizeWatchlistSymbol(item.symbol) === clean
  );
}

/**
 * Pure optimistic cache helper: appends `item` if absent without mutating input.
 */
export function addToCache(
  data: WatchlistQuotesResponse | undefined,
  item: Partial<WatchlistQuoteItem> & { symbol: string }
): WatchlistQuotesResponse {
  const clean = normalizeWatchlistSymbol(item.symbol);
  const existing = data?.items ?? [];

  if (existing.some((row) => normalizeWatchlistSymbol(row.symbol) === clean)) {
    return data ?? { count: existing.length, items: existing };
  }

  const nextItem: WatchlistQuoteItem = {
    symbol: clean,
    added_at: item.added_at ?? new Date().toISOString(),
    sector: item.sector ?? null,
    close: item.close ?? null,
    day_change_pct: item.day_change_pct ?? null,
    signal: item.signal ?? null,
    confidence: item.confidence ?? null,
    risk_rating: item.risk_rating ?? null,
    as_of: item.as_of ?? null,
    is_stale: item.is_stale ?? null,
  };

  const nextItems = [...existing, nextItem];
  return {
    count: nextItems.length,
    items: nextItems,
  };
}

/**
 * Pure optimistic cache helper: removes `symbol` without mutating input.
 */
export function removeFromCache(
  data: WatchlistQuotesResponse | undefined,
  symbol: string
): WatchlistQuotesResponse {
  const clean = normalizeWatchlistSymbol(symbol);
  const existing = data?.items ?? [];
  const nextItems = existing.filter(
    (row) => normalizeWatchlistSymbol(row.symbol) !== clean
  );
  return {
    count: nextItems.length,
    items: nextItems,
  };
}
