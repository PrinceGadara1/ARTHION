import { describe, expect, it } from "vitest";

import {
  addToCache,
  isInWatchlist,
  normalizeWatchlistSymbol,
  removeFromCache,
  type WatchlistQuotesResponse,
} from "@/lib/watchlist/cache";

const SEED: WatchlistQuotesResponse = {
  count: 2,
  items: [
    { symbol: "TCS", sector: "IT", close: 4120.5, day_change_pct: 1.2 },
    { symbol: "RELIANCE", sector: "Energy", close: 1258.4, day_change_pct: -0.4 },
  ],
};

describe("watchlist cache helpers", () => {
  it("normalizes lowercase and .NS symbols", () => {
    expect(normalizeWatchlistSymbol(" tcs.ns ")).toBe("TCS");
    expect(normalizeWatchlistSymbol("hdfcbank")).toBe("HDFCBANK");
  });

  it("adds a symbol immutably and keeps count in sync", () => {
    const next = addToCache(SEED, { symbol: "infy.ns", sector: "IT", close: 1820 });
    expect(next.count).toBe(3);
    expect(next.items.map((i) => i.symbol)).toEqual(["TCS", "RELIANCE", "INFY"]);
    expect(next.items[2].sector).toBe("IT");
    expect(next.items[2].close).toBe(1820);
    // Original cache unchanged
    expect(SEED.count).toBe(2);
    expect(SEED.items).toHaveLength(2);
  });

  it("initializes an empty cache when undefined", () => {
    const next = addToCache(undefined, { symbol: "TCS" });
    expect(next.count).toBe(1);
    expect(next.items[0].symbol).toBe("TCS");
    expect(next.items[0].close).toBeNull();
  });

  it("is idempotent when adding an existing symbol", () => {
    const next = addToCache(SEED, { symbol: "tcs.ns" });
    expect(next.count).toBe(2);
    expect(next.items.map((i) => i.symbol)).toEqual(["TCS", "RELIANCE"]);
    expect(next).toBe(SEED);
  });

  it("removes a symbol immutably and ignores absent symbols", () => {
    const afterRemove = removeFromCache(SEED, "tcs.ns");
    expect(afterRemove.count).toBe(1);
    expect(afterRemove.items.map((i) => i.symbol)).toEqual(["RELIANCE"]);
    expect(SEED.count).toBe(2);

    const afterAbsent = removeFromCache(SEED, "SBIN");
    expect(afterAbsent.count).toBe(2);

    const fromEmpty = removeFromCache(undefined, "TCS");
    expect(fromEmpty).toEqual({ count: 0, items: [] });
  });

  it("checks membership case-insensitively", () => {
    expect(isInWatchlist(SEED, "tcs.ns")).toBe(true);
    expect(isInWatchlist(SEED, "INFY")).toBe(false);
    expect(isInWatchlist(undefined, "TCS")).toBe(false);
  });
});
